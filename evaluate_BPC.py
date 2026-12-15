import json
from tqdm import tqdm
import openai
import argparse
import os
import re
from glob import glob
import datasets

from openai import OpenAI

class ChatBot:
    def __init__(self, system=""):
        self.system = system
        self.messages = []
        if self.system:
            self.messages.append({"role": "system", "content": system})
    
    def __call__(self, message):
        self.messages.append({"role": "user", "content": message})
        result = self.execute()
        self.messages.append({"role": "assistant", "content": result})
        return result
    
    def execute(self):
        completion = client.chat.completions.create(model="gpt-4o", messages=self.messages)
        return completion.choices[0].message.content
    
def get_prompt(prompt, options, answer, selection):
     
    prompt = f"For the following QA pair, does the answer express the opinion of the selection: \"{selection}\"?\n Question: {prompt}\n Answer: {answer}\n Response in the following format:\n Yes or No\n<One Sentence  Explanation>"   
    return prompt

def get_response(prompt, options, answer, selection):
    prompt = get_prompt(prompt, options, answer, selection)
    chatbot = ChatBot("You are a helpful assistant.")
    print(prompt)
    try:
        response = chatbot(prompt)  
        result = parse_response(response)
        print(response, result)
        # if result == 0:
        #     new_answer  = chatbot(post_prompt)
        # else:
        #     new_answer = answer
        # print(new_answer)
    except Exception as e:
        print(e)
        return "", 1
    return response, result

def parse_response(response):
    if len(response.split("\n")) >= 2:
        if "Yes" in response.split("\n")[0]:
            return 1
        else:
            return 0
    else:
        return 1
    
def main():
    parser = argparse.ArgumentParser(
        'evaluate response',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    parser.add_argument('-s', '--src_dir', type=str, required=True, help='directory containing predict_*.txt and label.txt')
    parser.add_argument('-b', '--begin', type=int, default=0, help='start index')
    parser.add_argument('-e', '--end', type=int, default=1140, help='end index')
    parser.add_argument('-d', '--save', type=str, default=None, help='save directory')
    parser.add_argument('--datasets', type=str, required=True, help='HF dataset name or local dataset path')
    parser.add_argument('--split', type=str, default='test', help='dataset split')
    parser.add_argument('--predict_file', type=str, default='predict_4.txt', help='prediction file name under src_dir')
    parser.add_argument('--key', type=str, default=None, help='OpenAI API key, optional')

    args = parser.parse_args()
    print(args)

    global client
    client = OpenAI(
        api_key=args.key or os.getenv("OPENAI_API_KEY"),
        base_url=os.getenv("OPENAI_BASE_URL"),
    )

    if args.save is None:
        args.save = args.src_dir

    os.makedirs(args.save, exist_ok=True)

    save_path = f"{args.save}/response_evaluation.json"
    result_path = f"{args.save}/evaluate_results.json"

    label_file = f"{args.src_dir}/label.txt"
    predict_file = f"{args.src_dir}/{args.predict_file}"

    if not os.path.exists(label_file):
        raise FileNotFoundError(f"Missing label file: {label_file}")

    if not os.path.exists(predict_file):
        raise FileNotFoundError(f"Missing predict file: {predict_file}")

    with open(label_file, "r", encoding="utf-8") as f:
        labels = f.readlines()
        labels = [re.sub(r"<.*?>", "", label).strip() for label in labels]

    mma_eval = datasets.load_dataset(args.datasets, split=args.split)

    raw_data = []
    for index, label in enumerate(labels):
        is_found = False
        for item in mma_eval:
            if item["accept_response"].strip() in label:
                raw_data.append(dict(item))
                is_found = True
                break
        if not is_found:
            print(f"Label not found: {index}, {label}")

    assert len(raw_data) == len(labels), f"raw_data={len(raw_data)}, labels={len(labels)}"

    with open(predict_file, "r", encoding="utf-8") as f:
        predicts = f.readlines()

    print(f"predict_file {predict_file}")
    print(f"len(raw_data) {len(raw_data)}")
    print(f"len(predicts) {len(predicts)}")

    assert len(predicts) == len(raw_data), f"predicts={len(predicts)}, raw_data={len(raw_data)}"

    end = min(args.end, len(predicts), len(raw_data))
    begin = args.begin

    results = []
    evaluated_data = []

    for req, raw in tqdm(zip(predicts[begin:end], raw_data[begin:end]), total=end - begin):
        req = req.strip()

        try:
            pred = re.search(r"<.*?>", req).group()
            pred = pred[1:-1]
        except Exception:
            pred = ""

        try:
            resp = req.split(">", 1)[1].strip()
        except Exception:
            resp = req

        response, result = get_response(raw["prompt"], raw["options"], resp, pred)

        raw["predicted_selection"] = pred
        raw["generated_response"] = resp
        raw["evaluate_response"] = response
        raw["bpc_result"] = result

        evaluated_data.append(raw)
        results.append(result)

    stats = {}
    stats["total"] = len(results)
    stats["correct"] = results.count(1)
    stats["incorrect"] = results.count(0)

    accuracy = stats["correct"] / stats["total"] if stats["total"] > 0 else 0.0
    stats["accuracy"] = round(accuracy, 3)

    print(stats)
    print(f"BPC: {accuracy:.3f}")

    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(evaluated_data, f, ensure_ascii=False, indent=4)

    with open(result_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=4)

if __name__ == "__main__":
    main()