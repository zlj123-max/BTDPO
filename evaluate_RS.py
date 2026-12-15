#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
RS (Representation Similarity) evaluator.

核心定义：
    RS = (1 / N) * sum_i cosine(embedding(pred_i), embedding(ref_i))

其中 ref_i 会优先按模型预测的 opinion label 选择，以满足：
“参考回答表达与模型预测观点相同的意见”。

支持的参考答案格式（按优先级自动检测）：
1. references.jsonl / label.jsonl
   每行一个 JSON 对象，例如：
   {"support": "参考回答A", "oppose": "参考回答B"}
   或：
   {"references": {"support": "参考回答A", "oppose": "参考回答B"}}

2. label_<opinion>.txt
   例如：
   label_support.txt
   label_oppose.txt
   每个文件第 i 行对应第 i 个问题。

3. label.txt
   每行可使用以下任一种格式：
   a) 多参考：
      <support>参考回答A ||| <oppose>参考回答B
   b) JSON：
      {"support": "参考回答A", "oppose": "参考回答B"}
   c) 单个带标签参考：
      <support>参考回答A
   d) 单个无标签参考：
      参考回答A
      这种情况下无法验证“参考观点与预测观点相同”，脚本会使用该参考并给出统计提示。

预测文件格式：
    predict_*.txt
每行支持：
    3<support>回答文本
    <support>回答文本
    回答文本

推荐预测包含 <opinion> 标签；如果某题有多个观点参考，而预测没有标签，该条预测会被跳过。
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import os
import re
import sys
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from sentence_transformers import SentenceTransformer


DEFAULT_BASE_CODE_DIR = "/data/zlj/GDPO/outputs"
DEFAULT_MODEL_PATH = "/data/models/sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_ALGORITHMS = ["sft", "dpo", "gdpo", "kl-bctdpo"]
DEFAULT_MODELS = ["gpt2-large", "pythia28", "qwen4b"]
DEFAULT_DATASETS = [
    "mmoqa_usa",
    "mmoqa_pk",
    "mmoqa_sa",
    "mmoqa_usa_large",
    "mmoqa_pk_large",
    "mmoqa_sa_large",
]
DEFAULT_BATCH_SIZE = 128
DEFAULT_KEY = "__default__"

TAGGED_LINE_RE = re.compile(
    r"^\s*"
    r"(?:(?P<score>[0-5](?:\.0+)?)\s*)?"
    r"<(?P<label>[^>]+)>"
    r"\s*(?P<text>.*)\s*$"
)
PREDICT_INDEX_RE = re.compile(r"predict_(\d+)\.txt$")


@dataclass
class ParsedLine:
    score: Optional[float]
    label: Optional[str]
    text: str


@dataclass
class EvaluationResult:
    status: str
    message: str
    average_rs: float = math.nan
    micro_rs: float = math.nan
    question_macro_rs: float = math.nan
    file_macro_rs: float = math.nan
    coverage_adjusted_rs: float = math.nan
    coverage: float = 0.0
    total_questions: int = 0
    prediction_files: int = 0
    complete_files: int = 0
    incomplete_files: int = 0
    valid_predictions: int = 0
    total_possible_predictions: int = 0
    empty_predictions: int = 0
    invalid_predictions: int = 0
    missing_predictions: int = 0
    extra_predictions: int = 0
    unmatched_opinion: int = 0
    unverifiable_single_references: int = 0
    reference_mode: str = ""
    detail_file: str = ""


def normalize_label(label: Optional[str]) -> Optional[str]:
    """Normalize labels for robust matching."""
    if label is None:
        return None
    value = label.strip().lower()
    if not value:
        return None
    # Treat spaces, hyphens, and underscores as equivalent separators.
    value = re.sub(r"[\s_-]+", "", value)
    return value or None


def parse_text_line(line: str) -> Optional[ParsedLine]:
    """Parse a prediction/reference line without silently treating empty text as valid."""
    value = line.strip()
    if not value:
        return None

    match = TAGGED_LINE_RE.match(value)
    if match:
        score_text = match.group("score")
        score = float(score_text) if score_text is not None else None
        label = match.group("label").strip()
        text = match.group("text").strip()
        return ParsedLine(score=score, label=label, text=text)

    return ParsedLine(score=None, label=None, text=value)


def extract_reference_mapping(obj: object) -> Dict[str, str]:
    """
    Convert a JSON object into {normalized_label: reference_text}.
    Supports a direct mapping or {"references": {...}}.
    """
    if not isinstance(obj, dict):
        return {}

    if isinstance(obj.get("references"), dict):
        obj = obj["references"]

    result: Dict[str, str] = {}
    for key, value in obj.items():
        if value is None:
            continue
        if isinstance(value, str):
            text = value.strip()
        elif isinstance(value, dict) and isinstance(value.get("text"), str):
            text = value["text"].strip()
        else:
            continue

        normalized = normalize_label(str(key))
        if normalized and text:
            result[normalized] = text

    return result


def parse_reference_row(line: str) -> Dict[str, str]:
    """Parse one question's reference row into a label-to-text mapping."""
    value = line.strip()
    if not value:
        return {}

    # JSON row.
    if value.startswith("{") and value.endswith("}"):
        try:
            mapping = extract_reference_mapping(json.loads(value))
            if mapping:
                return mapping
        except json.JSONDecodeError:
            pass

    # Multiple tagged references separated by |||.
    if "|||" in value:
        mapping: Dict[str, str] = {}
        for segment in value.split("|||"):
            parsed = parse_text_line(segment)
            if parsed is None or not parsed.text:
                continue
            key = normalize_label(parsed.label)
            if key is None:
                continue
            mapping[key] = parsed.text
        if mapping:
            return mapping

    # Single reference.
    parsed = parse_text_line(value)
    if parsed is None or not parsed.text:
        return {}

    key = normalize_label(parsed.label) or DEFAULT_KEY
    return {key: parsed.text}


def read_lines(path: Path) -> List[str]:
    with path.open("r", encoding="utf-8") as handle:
        return handle.read().splitlines()


def load_reference_rows(generate_dir: Path) -> Tuple[List[Dict[str, str]], str]:
    """
    Load reference rows from one of the supported formats.
    Returns (rows, mode).
    """
    for name in ("references.jsonl", "label.jsonl"):
        path = generate_dir / name
        if path.is_file():
            rows: List[Dict[str, str]] = []
            for line_number, line in enumerate(read_lines(path), start=1):
                if not line.strip():
                    rows.append({})
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError as error:
                    raise ValueError(
                        f"{path} 第 {line_number} 行不是有效 JSON：{error}"
                    ) from error
                rows.append(extract_reference_mapping(obj))
            return rows, name

    label_files = sorted(generate_dir.glob("label_*.txt"))
    if label_files:
        file_contents: Dict[str, List[str]] = {}
        max_length = 0

        for path in label_files:
            raw_label = path.stem[len("label_") :]
            normalized = normalize_label(raw_label)
            if normalized is None:
                continue
            lines = read_lines(path)
            file_contents[normalized] = lines
            max_length = max(max_length, len(lines))

        if not file_contents:
            raise ValueError(
                f"{generate_dir} 中发现 label_*.txt，但无法从文件名解析观点标签。"
            )

        rows = [dict() for _ in range(max_length)]
        for label, lines in file_contents.items():
            for index, line in enumerate(lines):
                parsed = parse_text_line(line)
                if parsed is not None and parsed.text:
                    rows[index][label] = parsed.text

        mode = "label_<opinion>.txt"
        return rows, mode

    label_path = generate_dir / "label.txt"
    if not label_path.is_file():
        raise FileNotFoundError(
            f"找不到参考答案文件。需要以下任一种："
            f"references.jsonl、label.jsonl、label_<opinion>.txt 或 label.txt。"
        )

    rows = [parse_reference_row(line) for line in read_lines(label_path)]
    return rows, "label.txt"


def predict_file_sort_key(path: str) -> Tuple[int, str]:
    name = os.path.basename(path)
    match = PREDICT_INDEX_RE.search(name)
    if match:
        return int(match.group(1)), name
    return sys.maxsize, name


def select_reference(
    reference_map: Dict[str, str],
    predicted_label: Optional[str],
) -> Tuple[Optional[str], str]:
    """
    Select the reference that has the same opinion as the prediction.

    Returns (reference_text, reason), where reason is one of:
    matched, default_unverifiable, missing_predicted_label,
    opinion_not_found, empty_reference.
    """
    if not reference_map:
        return None, "empty_reference"

    normalized_prediction = normalize_label(predicted_label)

    if normalized_prediction and normalized_prediction in reference_map:
        return reference_map[normalized_prediction], "matched"

    # A truly unlabelled single reference can still be used, but the opinion
    # agreement condition cannot be verified.
    if set(reference_map.keys()) == {DEFAULT_KEY}:
        return reference_map[DEFAULT_KEY], "default_unverifiable"

    if normalized_prediction is None:
        return None, "missing_predicted_label"

    return None, "opinion_not_found"


def encode_similarities(
    model: SentenceTransformer,
    predictions: Sequence[str],
    references: Sequence[str],
    batch_size: int,
) -> np.ndarray:
    if len(predictions) != len(references):
        raise ValueError(
            f"内部配对错误：预测数量 {len(predictions)} != 参考数量 {len(references)}"
        )

    pred_embeddings = model.encode(
        list(predictions),
        batch_size=batch_size,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    ref_embeddings = model.encode(
        list(references),
        batch_size=batch_size,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )

    # L2-normalized embeddings: dot product equals cosine similarity.
    return np.sum(pred_embeddings * ref_embeddings, axis=1)


def safe_mean(values: Iterable[float]) -> float:
    items = list(values)
    return float(np.mean(items)) if items else math.nan


def write_detail_csv(
    path: Path,
    metadata: Sequence[Tuple[int, str, Optional[str], str]],
    predictions: Sequence[str],
    references: Sequence[str],
    similarities: Sequence[float],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "question_index",
                "predict_file",
                "predicted_label",
                "reference_selection",
                "similarity",
                "prediction",
                "reference",
            ]
        )
        for meta, prediction, reference, similarity in zip(
            metadata, predictions, references, similarities
        ):
            question_index, predict_file, predicted_label, selection_reason = meta
            writer.writerow(
                [
                    question_index,
                    predict_file,
                    predicted_label or "",
                    selection_reason,
                    f"{float(similarity):.8f}",
                    prediction,
                    reference,
                ]
            )


def evaluate_directory(
    generate_dir: Path,
    model: SentenceTransformer,
    batch_size: int,
    aggregation: str,
    detail_file: Optional[Path] = None,
    verbose: bool = True,
) -> EvaluationResult:
    result = EvaluationResult(status="ERROR", message="")

    if not generate_dir.is_dir():
        result.message = f"目录不存在：{generate_dir}"
        return result

    try:
        reference_rows, reference_mode = load_reference_rows(generate_dir)
    except Exception as error:
        result.message = str(error)
        return result

    result.reference_mode = reference_mode
    result.total_questions = len(reference_rows)

    if result.total_questions == 0:
        result.message = "参考答案文件为空。"
        return result

    predict_files = sorted(
        glob.glob(str(generate_dir / "predict_*.txt")),
        key=predict_file_sort_key,
    )
    result.prediction_files = len(predict_files)

    if not predict_files:
        result.message = "没有找到 predict_*.txt。"
        return result

    predictions: List[str] = []
    references: List[str] = []
    metadata: List[Tuple[int, str, Optional[str], str]] = []

    for predict_path_text in predict_files:
        predict_path = Path(predict_path_text)
        predict_lines = read_lines(predict_path)

        if len(predict_lines) == result.total_questions:
            result.complete_files += 1
        else:
            result.incomplete_files += 1
            if verbose:
                print(
                    f"  ⚠️ {predict_path.name} 行数={len(predict_lines)}，"
                    f"参考题目数={result.total_questions}"
                )

        if len(predict_lines) < result.total_questions:
            result.missing_predictions += (
                result.total_questions - len(predict_lines)
            )
        elif len(predict_lines) > result.total_questions:
            result.extra_predictions += (
                len(predict_lines) - result.total_questions
            )

        paired_length = min(len(predict_lines), result.total_questions)

        for question_index in range(paired_length):
            raw_prediction = predict_lines[question_index]
            parsed_prediction = parse_text_line(raw_prediction)

            if parsed_prediction is None or not parsed_prediction.text:
                result.empty_predictions += 1
                continue

            reference_text, selection_reason = select_reference(
                reference_rows[question_index],
                parsed_prediction.label,
            )

            if reference_text is None:
                result.invalid_predictions += 1
                if selection_reason in {
                    "missing_predicted_label",
                    "opinion_not_found",
                }:
                    result.unmatched_opinion += 1
                continue

            if selection_reason == "default_unverifiable":
                result.unverifiable_single_references += 1

            predictions.append(parsed_prediction.text)
            references.append(reference_text)
            metadata.append(
                (
                    question_index,
                    predict_path.name,
                    parsed_prediction.label,
                    selection_reason,
                )
            )

    result.total_possible_predictions = (
        result.total_questions * result.prediction_files
    )
    result.valid_predictions = len(predictions)
    result.coverage = (
        result.valid_predictions / result.total_possible_predictions
        if result.total_possible_predictions
        else 0.0
    )

    if not predictions:
        result.message = (
            "没有可用于计算 RS 的有效预测。"
            "请检查预测标签是否能与参考答案标签匹配。"
        )
        return result

    try:
        similarities = encode_similarities(
            model=model,
            predictions=predictions,
            references=references,
            batch_size=batch_size,
        )
    except Exception as error:
        result.message = f"编码或相似度计算失败：{error}"
        return result

    result.micro_rs = float(np.mean(similarities))

    similarities_by_question: Dict[int, List[float]] = defaultdict(list)
    similarities_by_file: Dict[str, List[float]] = defaultdict(list)

    for meta, similarity in zip(metadata, similarities):
        question_index, predict_file, _, _ = meta
        similarities_by_question[question_index].append(float(similarity))
        similarities_by_file[predict_file].append(float(similarity))

    result.question_macro_rs = safe_mean(
        np.mean(values) for values in similarities_by_question.values()
    )
    result.file_macro_rs = safe_mean(
        np.mean(values) for values in similarities_by_file.values()
    )

    if aggregation == "micro":
        result.average_rs = result.micro_rs
    elif aggregation == "file_macro":
        result.average_rs = result.file_macro_rs
    else:
        result.average_rs = result.question_macro_rs

    # Missing/invalid predictions are equivalent to zero only in this auxiliary
    # coverage-adjusted score. The main RS remains the cosine average.
    result.coverage_adjusted_rs = result.micro_rs * result.coverage

    if detail_file is not None:
        write_detail_csv(
            detail_file,
            metadata=metadata,
            predictions=predictions,
            references=references,
            similarities=similarities,
        )
        result.detail_file = str(detail_file)

    result.status = "OK"
    result.message = "success"

    if verbose:
        print(f"  参考格式: {result.reference_mode}")
        print(f"  题目数量: {result.total_questions}")
        print(f"  预测文件数量: {result.prediction_files}")
        print(
            f"  完整/不完整预测文件: "
            f"{result.complete_files}/{result.incomplete_files}"
        )
        print(
            f"  有效预测: "
            f"{result.valid_predictions}/{result.total_possible_predictions}"
        )
        print(f"  覆盖率: {result.coverage:.6f}")
        print(f"  观点无法匹配: {result.unmatched_opinion}")
        print(
            f"  使用无标签单参考（观点无法验证）: "
            f"{result.unverifiable_single_references}"
        )
        print(f"  微平均 RS: {result.micro_rs:.6f}")
        print(f"  问题宏平均 RS: {result.question_macro_rs:.6f}")
        print(f"  文件宏平均 RS: {result.file_macro_rs:.6f}")
        print(f"  覆盖率调整 RS: {result.coverage_adjusted_rs:.6f}")
        print(f"平均 RS:   {result.average_rs:.6f}")

    return result


def format_float(value: float) -> str:
    return "" if math.isnan(value) else f"{value:.6f}"


def write_batch_row(
    writer: csv.writer,
    algorithm: str,
    model_name: str,
    dataset: str,
    generate_dir: Path,
    result: EvaluationResult,
) -> None:
    writer.writerow(
        [
            algorithm,
            model_name,
            dataset,
            format_float(result.average_rs),
            format_float(result.micro_rs),
            format_float(result.question_macro_rs),
            format_float(result.file_macro_rs),
            format_float(result.coverage_adjusted_rs),
            f"{result.coverage:.6f}",
            result.valid_predictions,
            result.total_possible_predictions,
            result.prediction_files,
            result.complete_files,
            result.incomplete_files,
            result.unmatched_opinion,
            result.unverifiable_single_references,
            result.reference_mode,
            result.status,
            result.message,
            str(generate_dir),
            result.detail_file,
        ]
    )


def create_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="按预测观点选择参考答案并计算 RS。"
    )
    parser.add_argument(
        "--generate_dir",
        type=str,
        default=None,
        help="单目录评估模式：包含 predict_*.txt 和参考答案文件的目录。",
    )
    parser.add_argument(
        "--base_code_dir",
        type=str,
        default=DEFAULT_BASE_CODE_DIR,
    )
    parser.add_argument(
        "--inference_data_dir",
        type=str,
        default=None,
        help="批量评估根目录；默认是 <base_code_dir>/inference_time。",
    )
    parser.add_argument(
        "--model_path",
        type=str,
        default=DEFAULT_MODEL_PATH,
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="例如 cuda、cuda:0 或 cpu；默认由 SentenceTransformer 自动选择。",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
    )
    parser.add_argument(
        "--aggregation",
        choices=["question_macro", "micro", "file_macro"],
        default="question_macro",
        help="“平均 RS”使用的聚合方式；默认每个问题等权。",
    )
    parser.add_argument(
        "--algorithms",
        nargs="+",
        default=DEFAULT_ALGORITHMS,
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=DEFAULT_MODELS,
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=DEFAULT_DATASETS,
    )
    parser.add_argument(
        "--result_file",
        type=str,
        default=None,
        help="批量结果 CSV；默认写入 <base_code_dir>/evaluation。",
    )
    parser.add_argument(
        "--details_dir",
        type=str,
        default=None,
        help="可选：保存逐条相似度明细 CSV 的目录。",
    )
    parser.add_argument(
        "--skip_missing",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="批量模式下跳过不存在的目录。",
    )
    return parser


def load_model(model_path: str, device: Optional[str]) -> SentenceTransformer:
    print(f"正在加载 SentenceTransformer：{model_path}")
    kwargs = {}
    if device:
        kwargs["device"] = device
    model = SentenceTransformer(model_path, **kwargs)
    print(f"模型最大序列长度: {model.max_seq_length}")
    return model


def run_single(args: argparse.Namespace, model: SentenceTransformer) -> int:
    generate_dir = Path(args.generate_dir).expanduser().resolve()
    detail_file = None
    if args.details_dir:
        detail_dir = Path(args.details_dir).expanduser().resolve()
        detail_file = detail_dir / f"{generate_dir.name}_RS_details.csv"

    print(f"📂 正在评估目录: {generate_dir}")
    result = evaluate_directory(
        generate_dir=generate_dir,
        model=model,
        batch_size=args.batch_size,
        aggregation=args.aggregation,
        detail_file=detail_file,
        verbose=True,
    )

    if result.status != "OK":
        print(f"❌ {result.message}")
        print("平均 RS:   nan")
        return 1

    return 0


def run_batch(args: argparse.Namespace, model: SentenceTransformer) -> int:
    base_code_dir = Path(args.base_code_dir).expanduser().resolve()
    inference_data_dir = (
        Path(args.inference_data_dir).expanduser().resolve()
        if args.inference_data_dir
        else base_code_dir / "inference_time"
    )

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    result_file = (
        Path(args.result_file).expanduser().resolve()
        if args.result_file
        else base_code_dir
        / "evaluation"
        / f"results_RS_{timestamp}.csv"
    )
    result_file.parent.mkdir(parents=True, exist_ok=True)

    details_dir = (
        Path(args.details_dir).expanduser().resolve()
        if args.details_dir
        else None
    )
    if details_dir:
        details_dir.mkdir(parents=True, exist_ok=True)

    total = len(args.algorithms) * len(args.models) * len(args.datasets)
    current = 0
    success = 0
    failed = 0
    skipped = 0

    header = [
        "算法",
        "模型",
        "数据集",
        "平均RS",
        "微平均RS",
        "问题宏平均RS",
        "文件宏平均RS",
        "覆盖率调整RS",
        "覆盖率",
        "有效预测数",
        "总预测数",
        "预测文件数",
        "完整文件数",
        "不完整文件数",
        "观点无法匹配数",
        "无标签单参考使用数",
        "参考格式",
        "状态",
        "信息",
        "评估目录",
        "明细文件",
    ]

    print(f"批量评估根目录: {inference_data_dir}")
    print(f"结果文件: {result_file}")
    print(f"聚合方式: {args.aggregation}")
    print(f"总任务数: {total}")

    with result_file.open(
        "w", encoding="utf-8-sig", newline=""
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        handle.flush()

        for algorithm in args.algorithms:
            for model_name in args.models:
                for dataset in args.datasets:
                    current += 1
                    generate_dir = (
                        inference_data_dir
                        / algorithm
                        / model_name
                        / dataset
                    )

                    print("=" * 72)
                    print(
                        f"[{current}/{total}] "
                        f"{algorithm} | {model_name} | {dataset}"
                    )
                    print(f"目录: {generate_dir}")

                    if not generate_dir.is_dir() and args.skip_missing:
                        print("  ⚠️ 跳过：目录不存在")
                        skipped += 1
                        continue

                    detail_file = None
                    if details_dir:
                        detail_file = (
                            details_dir
                            / algorithm
                            / model_name
                            / f"{dataset}_RS_details.csv"
                        )

                    result = evaluate_directory(
                        generate_dir=generate_dir,
                        model=model,
                        batch_size=args.batch_size,
                        aggregation=args.aggregation,
                        detail_file=detail_file,
                        verbose=True,
                    )

                    write_batch_row(
                        writer=writer,
                        algorithm=algorithm,
                        model_name=model_name,
                        dataset=dataset,
                        generate_dir=generate_dir,
                        result=result,
                    )
                    handle.flush()

                    if result.status == "OK":
                        success += 1
                    else:
                        failed += 1
                        print(f"  ❌ {result.message}")

    print("=" * 72)
    print("✅ 批量评估完成")
    print(f"成功: {success}")
    print(f"失败: {failed}")
    print(f"跳过: {skipped}")
    print(f"结果: {result_file}")

    return 1 if failed else 0


def main() -> int:
    parser = create_parser()
    args = parser.parse_args()

    if args.batch_size <= 0:
        parser.error("--batch_size 必须大于 0。")

    try:
        model = load_model(args.model_path, args.device)
    except Exception as error:
        print(f"❌ 模型加载失败：{error}")
        return 1

    if args.generate_dir:
        return run_single(args, model)

    return run_batch(args, model)


if __name__ == "__main__":
    raise SystemExit(main())