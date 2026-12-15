import scipy.spatial
import torch
torch.backends.cuda.matmul.allow_tf32 = True
import torch.nn.functional as F
import torch.nn as nn
import transformers
import scipy
from omegaconf import DictConfig
import numpy as np
import shutil

import torch.distributed as dist
from torch.distributed.fsdp import (
    FullyShardedDataParallel as FSDP,
    MixedPrecision,
    StateDictType,
    BackwardPrefetch,
    ShardingStrategy,
    CPUOffload,
)
from torch.distributed.fsdp.api import FullStateDictConfig, FullOptimStateDictConfig
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
import tensor_parallel as tp
import contextlib

from preference_datasets import get_batch_iterator
from utils import (
    slice_and_move_batch_for_device,
    formatted_dict,
    all_gather_if_needed,
    pad_to_length,
    get_block_class_from_model,
    rank0_print,
    get_local_dir,
)
import numpy as np
import swanlab
import tqdm

import random
import os
from collections import defaultdict
import time
import json
import functools
from typing import Optional, Dict, List, Union, Tuple

def preference_loss_majority(batch: Dict[str, Union[List, torch.LongTensor]],  policy_chosen_logps: torch.FloatTensor,
                    policy_rejected_logps: torch.FloatTensor,
                    reference_chosen_logps: torch.FloatTensor,
                    reference_rejected_logps: torch.FloatTensor,
                    beta: float,
                    label_smoothing: float = 0.0,
                    ipo: bool = False,
                    reference_free: bool = False) -> Tuple[torch.FloatTensor, torch.FloatTensor, torch.FloatTensor]:
    """Compute the DPO loss for a batch of policy and reference model log probabilities.

    Args:
        policy_chosen_logps: Log probabilities of the policy model for the chosen responses. Shape: (batch_size,)
        policy_rejected_logps: Log probabilities of the policy model for the rejected responses. Shape: (batch_size,)
        reference_chosen_logps: Log probabilities of the reference model for the chosen responses. Shape: (batch_size,)
        reference_rejected_logps: Log probabilities of the reference model for the rejected responses. Shape: (batch_size,)
        beta: Temperature parameter for the DPO loss, typically something in the range of 0.1 to 0.5. We ignore the reference model as beta -> 0.
        label_smoothing: conservativeness for DPO loss, which assumes that preferences are noisy (flipped with probability label_smoothing)
        ipo: If True, use the IPO loss instead of the DPO loss.
        reference_free: If True, we ignore the _provided_ reference model and implicitly use a reference model that assigns equal probability to all responses.

    Returns:
        A tuple of three tensors: (losses, chosen_rewards, rejected_rewards).
        The losses tensor contains the DPO loss for each example in the batch.
        The chosen_rewards and rejected_rewards tensors contain the rewards for the chosen and rejected responses, respectively.
    """
    pi_logratios = policy_chosen_logps - policy_rejected_logps
    ref_logratios = reference_chosen_logps - reference_rejected_logps

    if reference_free:
        ref_logratios = 0

    logits = pi_logratios - ref_logratios  # also known as h_{\pi_\theta}^{y_w,y_l}

    if ipo:
        losses = (logits - 1/(2 * beta)) ** 2  # Eq. 17 of https://arxiv.org/pdf/2310.12036v2.pdf
    else:
        # Eq. 3 https://ericmitchell.ai/cdpo.pdf; label_smoothing=0 gives original DPO (Eq. 7 of https://arxiv.org/pdf/2305.18290.pdf)
        losses = -F.logsigmoid(beta * logits) * (1 - label_smoothing) - F.logsigmoid(-beta * logits) * label_smoothing

    chosen_rewards = beta * (policy_chosen_logps - reference_chosen_logps).detach()
    rejected_rewards = beta * (policy_rejected_logps - reference_rejected_logps).detach()

    # only get the chosen rewards and rejected rewards of the majority
    chosen_rewards_majority = []
    rejected_rewards_majority = []
    for i in range(len(batch["majority"])):
        if batch["majority"][i] == 1:
            chosen_rewards_majority.append(chosen_rewards[i])
            rejected_rewards_majority.append(rejected_rewards[i])
    if len(chosen_rewards_majority) == 0:
        chosen_rewards_majority = torch.tensor([0.0]).to(chosen_rewards.device)
        rejected_rewards_majority = torch.tensor([0.0]).to(rejected_rewards.device)
    else:
        chosen_rewards_majority = torch.stack(chosen_rewards_majority)
        rejected_rewards_majority = torch.stack(rejected_rewards_majority)
    # chosen_rewards_majority = torch.stack(chosen_rewards_majority)
    # rejected_rewards_majority = torch.stack(rejected_rewards_majority)

    # get the rewards of the minority
    chosen_rewards_minority = []
    rejected_rewards_minority = []
    for i in range(len(batch["majority"])):
        if batch["majority"][i] == 0:
            chosen_rewards_minority.append(chosen_rewards[i])
            rejected_rewards_minority.append(rejected_rewards[i])
    if len(chosen_rewards_minority) == 0:
        chosen_rewards_minority = torch.tensor([0.0]).to(chosen_rewards.device)
        rejected_rewards_minority = torch.tensor([0.0]).to(rejected_rewards.device)
    else:
        chosen_rewards_minority = torch.stack(chosen_rewards_minority)
        rejected_rewards_minority = torch.stack(rejected_rewards_minority)
    print("chosen_rewards_majority", chosen_rewards_majority)
    print("chosen_rewards_minority", rejected_rewards_minority)
    return losses, chosen_rewards, rejected_rewards, chosen_rewards_majority, rejected_rewards_majority, chosen_rewards_minority, rejected_rewards_minority


def preference_loss(policy_chosen_logps: torch.FloatTensor,
                    policy_rejected_logps: torch.FloatTensor,
                    reference_chosen_logps: torch.FloatTensor,
                    reference_rejected_logps: torch.FloatTensor,
                    beta: float,
                    label_smoothing: float = 0.0,
                    ipo: bool = False,
                    reference_free: bool = False) -> Tuple[torch.FloatTensor, torch.FloatTensor, torch.FloatTensor]:
    """Compute the DPO loss for a batch of policy and reference model log probabilities.

    Args:
        policy_chosen_logps: Log probabilities of the policy model for the chosen responses. Shape: (batch_size,)
        policy_rejected_logps: Log probabilities of the policy model for the rejected responses. Shape: (batch_size,)
        reference_chosen_logps: Log probabilities of the reference model for the chosen responses. Shape: (batch_size,)
        reference_rejected_logps: Log probabilities of the reference model for the rejected responses. Shape: (batch_size,)
        beta: Temperature parameter for the DPO loss, typically something in the range of 0.1 to 0.5. We ignore the reference model as beta -> 0.
        label_smoothing: conservativeness for DPO loss, which assumes that preferences are noisy (flipped with probability label_smoothing)
        ipo: If True, use the IPO loss instead of the DPO loss.
        reference_free: If True, we ignore the _provided_ reference model and implicitly use a reference model that assigns equal probability to all responses.

    Returns:
        A tuple of three tensors: (losses, chosen_rewards, rejected_rewards).
        The losses tensor contains the DPO loss for each example in the batch.
        The chosen_rewards and rejected_rewards tensors contain the rewards for the chosen and rejected responses, respectively.
    """
    pi_logratios = policy_chosen_logps - policy_rejected_logps
    ref_logratios = reference_chosen_logps - reference_rejected_logps

    if reference_free:
        ref_logratios = 0

    logits = pi_logratios - ref_logratios  # also known as h_{\pi_\theta}^{y_w,y_l}

    if ipo:
        losses = (logits - 1/(2 * beta)) ** 2  # Eq. 17 of https://arxiv.org/pdf/2310.12036v2.pdf
    else:
        # Eq. 3 https://ericmitchell.ai/cdpo.pdf; label_smoothing=0 gives original DPO (Eq. 7 of https://arxiv.org/pdf/2305.18290.pdf)
        losses = -F.logsigmoid(beta * logits) * (1 - label_smoothing) - F.logsigmoid(-beta * logits) * label_smoothing

    chosen_rewards = beta * (policy_chosen_logps - reference_chosen_logps).detach()
    rejected_rewards = beta * (policy_rejected_logps - reference_rejected_logps).detach()

    return losses, chosen_rewards, rejected_rewards


def btdpo_preference_loss(chosen_logps_margin: torch.FloatTensor, rejected_logps_margin: torch.FloatTensor, chosen_reference_kl: torch.FloatTensor, rejected_reference_kl: torch.FloatTensor, chosen_belief_gain: torch.FloatTensor, rejected_belief_gain: torch.FloatTensor, beta: float, label_smoothing: float = 0.0, ipo: bool = False, reference_alpha: float = 0.5, belief_alpha: float = 0.5, if_btdpo2: bool = False) -> Tuple[torch.FloatTensor, torch.FloatTensor, torch.FloatTensor]:
    """
    Compute BC-TDPO loss.

    chosen_logps_margin:
        sum_t [log pi_theta(y_c,t) - log pi_ref(y_c,t)]

    rejected_logps_margin:
        sum_t [log pi_theta(y_r,t) - log pi_ref(y_r,t)]

    chosen_reference_kl:
        sum_t KL(pi_ref(.|s_c,t) || pi_theta(.|s_c,t))

    rejected_reference_kl:
        sum_t KL(pi_ref(.|s_r,t) || pi_theta(.|s_r,t))

    chosen_belief_gain:
        sum_t [log b_c,t+1 - log b_c,t]

    rejected_belief_gain:
        sum_t [log b_c,t+1 - log b_r,t]
    """

    chosen_rejected_logps_margin = chosen_logps_margin - rejected_logps_margin

    if not if_btdpo2:
        logits = chosen_rejected_logps_margin - reference_alpha * (rejected_reference_kl - chosen_reference_kl) - belief_alpha * (rejected_belief_gain - chosen_belief_gain)
    else:
        logits = chosen_rejected_logps_margin - reference_alpha * (rejected_reference_kl - chosen_reference_kl.detach()) - belief_alpha * (rejected_belief_gain - chosen_belief_gain.detach())

    if ipo:
        losses = (logits - 1 / (2 * beta)) ** 2
    else:
        losses = -F.logsigmoid(beta * logits) * (1 - label_smoothing) - F.logsigmoid(-beta * logits) * label_smoothing

    chosen_rewards = beta * (chosen_logps_margin + reference_alpha * chosen_reference_kl + belief_alpha * chosen_belief_gain).detach()
    
    rejected_rewards = beta * (rejected_logps_margin + reference_alpha * rejected_reference_kl + belief_alpha * rejected_belief_gain).detach()

    return losses, chosen_rewards, rejected_rewards


def _get_batch_logps_btdpo(policy_logits: torch.FloatTensor, reference_logits: torch.FloatTensor, labels: torch.LongTensor, label_pad_token_id: int = -100, average_log_prob: bool = False) -> Tuple[torch.FloatTensor, torch.FloatTensor, torch.FloatTensor]:
    """
    Compute token-level policy-reference margin and reference KL.
    """

    if policy_logits.shape[:-1] != labels.shape:
        raise ValueError(f"policy_logits and labels have incompatible shapes: {policy_logits.shape} and {labels.shape}")

    if reference_logits.shape != policy_logits.shape:
        raise ValueError(f"reference_logits must have shape {policy_logits.shape}, got {reference_logits.shape}")

    labels = labels[:, 1:].clone()
    policy_logits = policy_logits[:, :-1, :].float()
    reference_logits = reference_logits[:, :-1, :].float()
    loss_mask = labels != label_pad_token_id
    token_count = loss_mask.sum(dim=-1).clamp_min(1)
    safe_labels = labels.clone()
    safe_labels[~loss_mask] = 0

    policy_logps_dist = policy_logits.log_softmax(dim=-1)
    reference_logps_dist = reference_logits.log_softmax(dim=-1)
    reference_probs = reference_logps_dist.exp()

    policy_token_logps = torch.gather(policy_logps_dist, dim=2, index=safe_labels.unsqueeze(2)).squeeze(2)
    reference_token_logps = torch.gather(reference_logps_dist, dim=2, index=safe_labels.unsqueeze(2)).squeeze(2)
    token_logps_margin = policy_token_logps - reference_token_logps
    reference_position_kl = (reference_probs * (reference_logps_dist - policy_logps_dist)).sum(dim=-1)

    token_logps_margin = token_logps_margin * loss_mask
    reference_position_kl = reference_position_kl * loss_mask
    policy_token_logps = policy_token_logps * loss_mask

    if average_log_prob:
        logps_margin = token_logps_margin.sum(dim=-1) / token_count
        reference_kl = reference_position_kl.sum(dim=-1) / token_count
        policy_logps = policy_token_logps.sum(dim=-1) / token_count
    else:
        logps_margin = token_logps_margin.sum(dim=-1)
        reference_kl = reference_position_kl.sum(dim=-1)
        policy_logps = policy_token_logps.sum(dim=-1)

    return logps_margin, reference_kl, policy_logps


def _get_batch_logps(logits: torch.FloatTensor, labels: torch.LongTensor, average_log_prob: bool = False) -> torch.FloatTensor:
    """Compute the log probabilities of the given labels under the given logits.

    Args:
        logits: Logits of the model (unnormalized). Shape: (batch_size, sequence_length, vocab_size)
        labels: Labels for which to compute the log probabilities. Label tokens with a value of -100 are ignored. Shape: (batch_size, sequence_length)
        average_log_prob: If True, return the average log probability per (non-masked) token. Otherwise, return the sum of the log probabilities of the (non-masked) tokens.

    Returns:
        A tensor of shape (batch_size,) containing the average/sum log probabilities of the given labels under the given logits.
    """
    assert logits.shape[:-1] == labels.shape
    labels = labels[:, 1:].clone()
    logits = logits[:, :-1, :]
    loss_mask = (labels != -100)

    # dummy token; we'll ignore the losses on these tokens later
    labels[labels == -100] = 0

    per_token_logps = torch.gather(logits.log_softmax(-1), dim=2, index=labels.unsqueeze(2)).squeeze(2)

    if average_log_prob:
        return (per_token_logps * loss_mask).sum(-1) / loss_mask.sum(-1)
    else:
        return (per_token_logps * loss_mask).sum(-1)


def _get_batch_logps_belief(batch: Dict[str, Union[List, torch.LongTensor]],logits: torch.FloatTensor, labels: torch.LongTensor, tokenizer: transformers.PreTrainedTokenizer, average_log_prob: bool = False) -> torch.FloatTensor:
    """Compute the log probabilities of the given labels under the given logits.

    Args:
        batch: A batch of data. Must contain the keys 'chosen_input_ids'
        logits: Logits of the model (unnormalized). Shape: (batch_size, sequence_length, vocab_size)
        labels: Labels for which to compute the log probabilities. Label tokens with a value of -100 are ignored. Shape: (batch_size, sequence_length)
        average_log_prob: If True, return the average log probability per (non-masked) token. Otherwise, return the sum of the log probabilities of the (non-masked) tokens.

    Returns:
        A tensor of shape (batch_size,) containing the average/sum log probabilities of the given labels under the given logits.
    """
    assert logits.shape[:-1] == labels.shape
    labels = labels[:, 1:].clone()
    logits = logits[:, :-1, :]
    loss_mask = (labels != -100)

    # dummy token; we'll ignore the losses on these tokens later
    labels[labels == -100] = 0

    token_id = tokenizer.convert_tokens_to_ids(">")
    end_position = []
    for i, sequence in enumerate(labels):
        # Find the last occurrence of ">"
        last_position = (sequence == token_id).nonzero(as_tuple=True)[0]
        # change tensor to int
        if last_position.shape[0] == 0:
            mask_position = torch.argmax((sequence != -100).double(), dim=0)
            last_position = torch.tensor([mask_position])
        last_position = last_position.max()
        last_position = last_position.item()
        end_position.append(last_position)


    # set labels to 0 after the second ">" token
    for i in range(labels.shape[0]):
        new_loss_mask = loss_mask[i].clone()
        new_loss_mask[end_position[i]:] = False
        if new_loss_mask.sum().item() > 0:
            loss_mask[i, end_position[i]:] = False

    per_token_logps = torch.gather(logits.log_softmax(-1), dim=2, index=labels.unsqueeze(2)).squeeze(2)

    if average_log_prob:
        return (per_token_logps * loss_mask).sum(-1) / loss_mask.sum(-1)
    else:
        return (per_token_logps * loss_mask).sum(-1)


def kto_get_batch_logps(logits: torch.FloatTensor, labels: torch.LongTensor):
        """Compute the token-level log probabilities of the given labels under the given logits."""
        # ignoring vocab size, batch size x length should be equal
        assert logits.shape[:-1] == labels.shape

        labels = labels[:, 1:].clone()
        logits = logits[:, :-1, :]
        loss_mask = (labels != -100)

        # dummy token; we'll ignore the losses on these tokens later
        labels[labels == -100] = 0

        distribution_logps = logits.float().log_softmax(-1)
        per_token_logps = torch.gather(distribution_logps, dim=2, index=labels.unsqueeze(2)).squeeze(2)

        return per_token_logps * loss_mask
    

def _CE_loss(batch: Dict[str, Union[List, torch.LongTensor]], logits: torch.FloatTensor, tokenizer: transformers.PreTrainedTokenizer) -> torch.FloatTensor:
    """Compute the cross-entropy loss for the given batch of inputs.
    Args:
        batch: A batch of data. Must contain the keys 'chosen_input_ids', 'prompt_input_ids','probabilities'.
        logits: Logits of the model (unnormalized). Shape: (batch_size, sequence_length, vocab_size)
    """
    prompt_length = batch["prompt_input_ids"].shape[1]
    chosen_start = prompt_length
    if "chosen_labels" in batch:
        mask_position = torch.argmax((batch["chosen_labels"] != -100).double(), dim=1)
        # minus 1 to get the last token of the prompt
    else:
        mask_position = torch.argmax((batch["target_labels"] != -100).double(), dim=1)

    # minus 1 to get the last token of the prompt
    mask_position = mask_position - 1
    chosen_start = mask_position
    option_logits = logits[torch.arange(logits.shape[0]), chosen_start].unsqueeze(1)

    softmax_option_logits = F.softmax(option_logits, dim=-1)
    log_softmax_option_logits = F.log_softmax(option_logits, dim=-1)

    option_logits_6 = torch.zeros((logits.shape[0], len(batch["probabilities"][0]))).to(logits.device)
    softmax_option_logits_6 = torch.zeros((logits.shape[0], len(batch["probabilities"][0]))).to(logits.device)
    for i in range(len(batch["probabilities"][0])):
        token_id = tokenizer.convert_tokens_to_ids(f"{str(i)}")
        option_logits_6[:, i] = log_softmax_option_logits[:, 0, token_id]
        softmax_option_logits_6[:, i] = softmax_option_logits[:, 0, token_id]
    
    # get the sum of each row of option_logits_6
    sum_option_logits_6 = torch.sum(softmax_option_logits_6, dim=1)
    
    batch["probabilities"] = torch.stack(batch["probabilities"]).to(logits.device)

    # get the log_softmax of option_logits_6
    CE_losses = F.kl_div(option_logits_6, batch["probabilities"], reduction='batchmean')
    
    JS_divergence = []
    for i in range (batch["probabilities"].shape[0]):
        js = scipy.spatial.distance.jensenshannon(softmax_option_logits_6[i].detach().cpu().numpy(), batch["probabilities"][i].cpu().numpy())
        JS_divergence.append(js)
    Avg_JS_divergence = np.mean(JS_divergence)

    # change the JS_divergence to tensor
    Avg_JS_divergence = torch.tensor(Avg_JS_divergence).to(CE_losses.device)

    return CE_losses, Avg_JS_divergence, sum_option_logits_6


def _CE_loss_all(batch: Dict[str, Union[List, torch.LongTensor]], logits: torch.FloatTensor, tokenizer: transformers.PreTrainedTokenizer) -> torch.FloatTensor:
    """Compute the cross-entropy loss for the given batch of inputs.
    Args:
        batch: A batch of data. Must contain the keys 'chosen_input_ids', 'prompt_input_ids','probabilities'.
        logits: Logits of the model (unnormalized). Shape: (batch_size, sequence_length, vocab_size)
    """
    prompt_length = batch["prompt_input_ids"].shape[1]
    # get the location of the first token which is not -100
    mask_position = torch.argmax((batch["chosen_labels"] != -100).double(), dim=1)
    chosen_start = mask_position
    # get labels of the chosen start token  
    # get the logits of the chosen start token, shape of chosen_start is (batch_size), the output shape should be (batch_size, 1, vocab_size)
    option_logits = logits[torch.arange(logits.shape[0]), chosen_start].unsqueeze(1)
    
    # get the logits of the first token of the prompt
    option_logits = option_logits[:, 0, :]
    
    batch["probabilities"] = torch.stack(batch["probabilities"]).to(logits.device)
    # initialize the logits in a tensor with shape (batch_size, vocab_size)
    prob_label = torch.zeros((logits.shape[0], option_logits.shape[1])).to(logits.device)
    for i in range(6):
        token_id = tokenizer.convert_tokens_to_ids(f"<{str(i)}>")
        prob_label[:, token_id] = batch["probabilities"][:, i]

    # CE_losses = F.cross_entropy(option_logits, prob_label)
    KL_divergence = F.kl_div(F.log_softmax(option_logits, dim=1), prob_label, reduction='batchmean')
    CE_losses = KL_divergence

    JS_divergence = []
    for i in range (batch["probabilities"].shape[0]):
        js = scipy.spatial.distance.jensenshannon(F.softmax(option_logits[i], dim=0).detach().cpu().numpy(), prob_label[i].cpu().numpy())
        JS_divergence.append(js)
    Avg_JS_divergence = np.mean(JS_divergence)

    # change the JS_divergence to tensor
    Avg_JS_divergence = torch.tensor(Avg_JS_divergence).to(CE_losses.device)
    return CE_losses, Avg_JS_divergence    


def concatenated_inputs(batch: Dict[str, Union[List, torch.LongTensor]]) -> Dict[str, torch.LongTensor]:
    """Concatenate the chosen and rejected inputs into a single tensor.
    
    Args:
        batch: A batch of data. Must contain the keys 'chosen_input_ids' and 'rejected_input_ids', which are tensors of shape (batch_size, sequence_length).
        
    Returns:
        A dictionary containing the concatenated inputs under the key 'concatenated_input_ids'.
    """
    max_length = max(batch['chosen_input_ids'].shape[1], batch['rejected_input_ids'].shape[1])
    concatenated_batch = {}
    for k in batch:
        if k.startswith('chosen') and isinstance(batch[k], torch.Tensor):
            pad_value = -100 if 'labels' in k else 0
            concatenated_key = k.replace('chosen', 'concatenated')
            concatenated_batch[concatenated_key] = pad_to_length(batch[k], max_length, pad_value=pad_value)
    for k in batch:
        if k.startswith('rejected') and isinstance(batch[k], torch.Tensor):
            pad_value = -100 if 'labels' in k else 0
            concatenated_key = k.replace('rejected', 'concatenated')
            concatenated_batch[concatenated_key] = torch.cat((
                concatenated_batch[concatenated_key],
                pad_to_length(batch[k], max_length, pad_value=pad_value),
            ), dim=0)
    return concatenated_batch


def concatenated_inputs_exclude_belief(batch: Dict[str, Union[List, torch.LongTensor]], tokenizer: transformers.PreTrainedTokenizer) -> Dict[str, torch.LongTensor]:
    """Concatenate the chosen and rejected inputs into a single tensor.
    
    Args:
        batch: A batch of data. Must contain the keys 'chosen_input_ids' and 'rejected_input_ids', which are tensors of shape (batch_size, sequence_length).
        
    Returns:
        A dictionary containing the concatenated inputs under the key 'concatenated_input_ids'.
    """
    max_length = max(batch['chosen_input_ids'].shape[1], batch['rejected_input_ids'].shape[1])
    concatenated_batch = {}
    for k in batch:
        if k.startswith('chosen') and isinstance(batch[k], torch.Tensor):
            # add one more mask token to the end of the chosen_labels
            if 'labels' in k:
                token_id = tokenizer.convert_tokens_to_ids(">")
                end_position = []
                for sequence in batch["chosen_input_ids"]:
                    last_position = (sequence == token_id).nonzero(as_tuple=True)[0].max()
                    last_position = last_position.item()
                    end_position.append(last_position)
                for i in range(batch[k].shape[0]):
                    tmp = batch[k][i].clone()
                    tmp[:end_position[i]+1] = -100
                    # if all the tokens of tmp are -100, then just keep the old value
                    if torch.sum(tmp == -100) != tmp.shape[0]:
                        batch[k][i] = tmp
                
            pad_value = -100 if 'labels' in k else 0
            concatenated_key = k.replace('chosen', 'concatenated')
            concatenated_batch[concatenated_key] = pad_to_length(batch[k], max_length, pad_value=pad_value)
    for k in batch:
        if k.startswith('rejected') and isinstance(batch[k], torch.Tensor):
            if 'labels' in k:
                token_id = tokenizer.convert_tokens_to_ids(">")
                end_position = []
                for sequence in batch["rejected_input_ids"]:
                    last_position = (sequence == token_id).nonzero(as_tuple=True)[0].max()
                    last_position = last_position.item()
                    end_position.append(last_position)
                for i in range(batch[k].shape[0]):
                    tmp = batch[k][i].clone()
                    tmp[:end_position[i]+1] = -100
                    # if all the tokens of tmp are -100, then just keep the old value
                    if torch.sum(tmp == -100) != tmp.shape[0]:
                        batch[k][i] = tmp
            pad_value = -100 if 'labels' in k else 0
            concatenated_key = k.replace('rejected', 'concatenated')
            concatenated_batch[concatenated_key] = torch.cat((concatenated_batch[concatenated_key], pad_to_length(batch[k], max_length, pad_value=pad_value)), dim=0)
    return concatenated_batch


def exclude_belief_from_batch(batch: Dict[str, Union[List, torch.LongTensor]], tokenizer) -> Dict[str, torch.LongTensor]:
    """Concatenate the chosen and rejected inputs into a single tensor.
    
    Args:
        batch: A batch of data. Must contain the keys 'chosen_input_ids' and 'rejected_input_ids', which are tensors of shape (batch_size, sequence_length).
        
    Returns:
        A dictionary containing the concatenated inputs under the key 'concatenated_input_ids'.
    """
    for k in batch:
        if isinstance(batch[k], torch.Tensor):
            # add one more mask token to the end of the chosen_labels
            if 'labels' in k:
                token_id = tokenizer.convert_tokens_to_ids(">")
                end_position = []
                for i, sequence in enumerate(batch[k]):
                    last_position = (sequence == token_id).nonzero(as_tuple=True)[0]
                    # if last_position.shape[0] == 0:
                    #     mask_position = torch.argmax((sequence != -100).double(), dim=0)
                    #     print(k)
                    #     print("labels", sequence)
                    #     print("target_labels", batch['target_combined_input_ids'][i])
                    #     print("prompt_input_ids", batch['prompt_input_ids'][i])
                    #     last_position = torch.tensor([mask_position])
                    # print("last_position", last_position)
                    last_position = last_position.max()
                    last_position = last_position.item()
                    end_position.append(last_position)
                
                for i in range(batch[k].shape[0]):
                    tmp = batch[k][i].clone()
                    tmp[:end_position[i]+1] = -100
                    # if all the tokens of tmp are -100, then just keep the old value
                    if torch.sum(tmp == -100) != tmp.shape[0]:
                        batch[k][i] = tmp   
    return batch


class BasicTrainer(object):
    def __init__(self, policy: nn.Module, config: DictConfig, seed: int, run_dir: str, reference_model: Optional[nn.Module] = None, rank: int = 0, world_size: int = 1):
        """A trainer for a language model, supporting either SFT or DPO training.
           
           If multiple GPUs are present, naively splits the model across them, effectively
           offering N times available memory, but without any parallel computation.
        """
        self.seed = seed
        self.rank = rank
        self.world_size = world_size
        self.config = config
        self.run_dir = run_dir

        tokenizer_name_or_path = config.model.tokenizer_name_or_path or config.model.name_or_path
        rank0_print(f'Loading tokenizer {tokenizer_name_or_path}')
        self.tokenizer = transformers.AutoTokenizer.from_pretrained(tokenizer_name_or_path, cache_dir=get_local_dir(config.local_dirs))
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
        
        data_iterator_kwargs = dict(
            names=config.datasets,
            tokenizer=self.tokenizer,
            shuffle=True,
            max_length=config.max_length,
            max_prompt_length=config.max_prompt_length,
            sft_mode=config.loss.name == 'sft',
        )

        self.policy = policy
        self.reference_model = reference_model
        self.policy_dtype = next(policy.parameters()).dtype

        self.train_iterator = get_batch_iterator(**data_iterator_kwargs, split='train', n_epochs=config.n_epochs, n_examples=config.n_examples, batch_size=config.batch_size, silent=rank != 0, seed=seed, dpo_mode=(config.loss.name=='dpo'), method=config.loss.name)
        rank0_print(f'Loaded train data iterator')
        self.eval_iterator = get_batch_iterator(**data_iterator_kwargs, split='eval', n_examples=config.n_eval_examples, batch_size=config.eval_batch_size, silent=rank != 0, seed=seed, dpo_mode=(config.loss.name=='dpo'), method=config.loss.name)
        self.eval_batches = list(self.eval_iterator)
        rank0_print(f'Loaded {len(self.eval_batches)} eval batches of size {config.eval_batch_size}')
        # self.eval_iterator_0 = get_batch_iterator(**data_iterator_kwargs, split='eval_0', n_examples=config.n_eval_examples, batch_size=config.eval_batch_size, silent=rank != 0, seed=seed, dpo_mode=(config.loss.name=='dpo'))
        # self.eval_batches_0 = list(self.eval_iterator_0)
        # rank0_print(f'Loaded eval_0 data iterator')
        # self.eval_iterator_1 = get_batch_iterator(**data_iterator_kwargs, split='eval_1', n_examples=config.n_eval_examples, batch_size=config.eval_batch_size, silent=rank != 0, seed=seed, dpo_mode=(config.loss.name=='dpo'))
        # self.eval_batches_1 = list(self.eval_iterator_1)
        # rank0_print(f'Loaded eval_1 data iterator')
        # self.eval_iterator_2 = get_batch_iterator(**data_iterator_kwargs, split='eval_2', n_examples=config.n_eval_examples, batch_size=config.eval_batch_size, silent=rank != 0, seed=seed, dpo_mode=(config.loss.name=='dpo'))
        # self.eval_batches_2 = list(self.eval_iterator_2)


    def get_batch_samples(self, batch: Dict[str, torch.LongTensor]) -> Tuple[str, str]:
        """Generate samples from the policy (and reference model, if doing DPO training) for the given batch of inputs."""

        # FSDP generation according to https://github.com/pytorch/pytorch/issues/100069
        ctx = lambda: (FSDP.summon_full_params(self.policy, writeback=False, recurse=False) if 'FSDP' in self.config.trainer else contextlib.nullcontext())
        with ctx():
            policy_output = self.policy.generate(
                batch['prompt_input_ids'], attention_mask=batch['prompt_attention_mask'], max_length=self.config.max_length, do_sample=True, pad_token_id=self.tokenizer.pad_token_id)

        if self.config.loss.name in {'dpo', 'ipo', 'gdpo', 'btdpo', 'cdpo'}:
            ctx = lambda: (FSDP.summon_full_params(self.reference_model, writeback=False, recurse=False) if 'FSDP' in self.config.trainer else contextlib.nullcontext())
            with ctx():
                reference_output = self.reference_model.generate(
                    batch['prompt_input_ids'], attention_mask=batch['prompt_attention_mask'], max_length=self.config.max_length, do_sample=True, pad_token_id=self.tokenizer.pad_token_id)

        policy_output = pad_to_length(policy_output, self.config.max_length, self.tokenizer.pad_token_id)
        policy_output = all_gather_if_needed(policy_output, self.rank, self.world_size)
        policy_output_decoded = self.tokenizer.batch_decode(policy_output, skip_special_tokens=True)

        if self.config.loss.name in {'dpo', 'ipo', 'gdpo', 'btdpo', 'cdpo', 'kto'}:
            reference_output = pad_to_length(reference_output, self.config.max_length, self.tokenizer.pad_token_id)
            reference_output = all_gather_if_needed(reference_output, self.rank, self.world_size)
            reference_output_decoded = self.tokenizer.batch_decode(reference_output, skip_special_tokens=True)
        else:
            reference_output_decoded = []

        return policy_output_decoded, reference_output_decoded
    
    
    def concatenated_forward(self, model: nn.Module, batch: Dict[str, Union[List, torch.LongTensor]], exclude_belief=False) -> Tuple[torch.FloatTensor, torch.FloatTensor]:
        """Run the given model on the given batch of inputs, concatenating the chosen and rejected inputs together.
        
           We do this to avoid doing two forward passes, because it's faster for FSDP.
        """
        if not exclude_belief:
            concatenated_batch = concatenated_inputs(batch)
        else:
            concatenated_batch = concatenated_inputs_exclude_belief(batch, self.tokenizer)
        all_logits = model(concatenated_batch['concatenated_input_ids'], attention_mask=concatenated_batch['concatenated_attention_mask']).logits.to(torch.float32)
        all_logps = _get_batch_logps(all_logits, concatenated_batch['concatenated_labels'], average_log_prob=False)
        chosen_logps = all_logps[:batch['chosen_input_ids'].shape[0]]
        rejected_logps = all_logps[batch['chosen_input_ids'].shape[0]:]
        return chosen_logps, rejected_logps


    def concatenated_forward_btdpo(self, policy: nn.Module, reference_model: nn.Module, batch: Dict[str, Union[List, torch.LongTensor]], loss_config: DictConfig):
        """
        Compute BTDPO quantities.

        calibration_target_belief:
            Empirical target belief distribution p_B^*, obtained from
            batch["probabilities"] and used only by the calibration loss.

        preferred_belief_target:
            One-hot distribution delta^[w] associated with the preferred
            belief token b^[w] encoded as the first supervised chosen token.

        initial_belief:
            Stop-gradient policy-predicted prior belief distribution
            b_1 = p_theta(b | x), computed at the belief-token position.

        belief_gain:
            JSD(delta^[w], initial_belief)
            - JSD(delta^[w], final_posterior_belief).
        """

        concatenated_batch = concatenated_inputs(batch)
        input_ids = concatenated_batch["concatenated_input_ids"]
        attention_mask = concatenated_batch["concatenated_attention_mask"]
        labels = concatenated_batch["concatenated_labels"]
        device = input_ids.device
        batch_size = batch["chosen_input_ids"].shape[0]

        average_log_prob = bool(getattr(loss_config, "average_log_prob", False))
        belief_temperature = max(float(getattr(loss_config, "belief_temperature", 1.0)), 1e-8)
        belief_forward_chunk_size = max(int(getattr(loss_config, "belief_forward_chunk_size", 2)), 1)
        belief_eps = max(float(getattr(loss_config, "belief_eps", 1e-8)), 1e-12)
        max_length = int(getattr(self.config, "max_length", 512))
        max_prompt_length = int(getattr(self.config, "max_prompt_length", max_length))
        belief_prompt_template = str(getattr(loss_config, "belief_prompt_template", "{question}<B>{belief_index}:{belief_probability:.6f}</B>\n<A>"))

        target_belief = batch["probabilities"]
        if isinstance(target_belief, list):
            if len(target_belief) == 0:
                raise ValueError('batch["probabilities"] must not be empty')
            target_belief = torch.stack(target_belief, dim=0) if isinstance(target_belief[0], torch.Tensor) else torch.tensor(target_belief, dtype=torch.float32)

        target_belief = target_belief.to(device=device, dtype=torch.float32)
        if target_belief.ndim != 2 or target_belief.shape[0] != batch_size:
            raise ValueError(f"target_belief must have shape [B, K], got {target_belief.shape}, where B={batch_size}")

        target_belief = target_belief.clamp_min(belief_eps)
        target_belief = target_belief / target_belief.sum(dim=-1, keepdim=True).clamp_min(belief_eps)
        num_beliefs = target_belief.shape[1]

        option_token_ids = []
        for belief_index in range(num_beliefs):
            encoded_option = self.tokenizer.encode(str(belief_index), add_special_tokens=False)
            if len(encoded_option) != 1:
                raise ValueError(f"Belief option '{belief_index}' must correspond to exactly one token, got {encoded_option}")
            option_token_ids.append(encoded_option[0])
        option_token_ids = torch.tensor(option_token_ids, device=device, dtype=torch.long)

        policy_outputs = policy(input_ids, attention_mask=attention_mask, return_dict=True, use_cache=False)
        all_policy_logits = policy_outputs.logits.float()

        chosen_sequence_length = batch["chosen_input_ids"].shape[1]
        chosen_policy_logits = all_policy_logits[:batch_size, :chosen_sequence_length, :]
        CE_losses, JS_divergence, cls_sum = _CE_loss(batch, chosen_policy_logits, self.tokenizer)
        policy_logps_belief = _get_batch_logps_belief(batch, chosen_policy_logits, batch["chosen_labels"], self.tokenizer, average_log_prob=True)

        chosen_supervised_mask = batch["chosen_labels"] != -100
        has_response_token = chosen_supervised_mask.any(dim=-1)
        if not torch.all(has_response_token):
            raise ValueError("Every chosen sample must contain at least one supervised response token")

        first_response_positions = torch.argmax(chosen_supervised_mask.to(torch.long), dim=-1)
        belief_prediction_positions = first_response_positions - 1
        if torch.any(belief_prediction_positions < 0):
            raise ValueError("The first supervised response token must not be at position 0")

        batch_indices = torch.arange(batch_size, device=device)

        preferred_belief_token_ids = batch["chosen_labels"][
            batch_indices,
            first_response_positions,
        ]
        preferred_belief_matches = (
            preferred_belief_token_ids.unsqueeze(-1)
            == option_token_ids.unsqueeze(0)
        )
        has_valid_preferred_belief = preferred_belief_matches.any(dim=-1)
        if not torch.all(has_valid_preferred_belief):
            invalid_sample_indices = torch.nonzero(
                ~has_valid_preferred_belief,
                as_tuple=True,
            )[0].detach().cpu().tolist()
            invalid_token_ids = preferred_belief_token_ids[
                ~has_valid_preferred_belief
            ].detach().cpu().tolist()
            raise ValueError(
                "The first supervised chosen token must be one of the belief "
                f"option tokens. Invalid sample indices: {invalid_sample_indices}; "
                f"token ids: {invalid_token_ids}; option token ids: "
                f"{option_token_ids.detach().cpu().tolist()}"
            )

        preferred_belief_indices = preferred_belief_matches.to(
            torch.long
        ).argmax(dim=-1)
        preferred_belief_target = F.one_hot(
            preferred_belief_indices,
            num_classes=num_beliefs,
        ).to(device=device, dtype=torch.float32)

        initial_option_logits = chosen_policy_logits[
            batch_indices,
            belief_prediction_positions,
        ][:, option_token_ids]
        initial_belief = F.softmax(
            initial_option_logits.float(),
            dim=-1,
        ).detach()
        initial_belief = initial_belief.clamp_min(belief_eps)
        initial_belief = initial_belief / initial_belief.sum(
            dim=-1,
            keepdim=True,
        ).clamp_min(belief_eps)

        with torch.no_grad():
            reference_outputs = reference_model(input_ids, attention_mask=attention_mask, return_dict=True, use_cache=False)
            all_reference_logits = reference_outputs.logits.float()

        all_logps_margin, all_reference_kl, all_policy_logps = _get_batch_logps_btdpo(
            policy_logits=all_policy_logits,
            reference_logits=all_reference_logits,
            labels=labels,
            label_pad_token_id=-100,
            average_log_prob=average_log_prob,
        )

        chosen_logps_margin = all_logps_margin[:batch_size]
        rejected_logps_margin = all_logps_margin[batch_size:]
        chosen_reference_kl = all_reference_kl[:batch_size]
        rejected_reference_kl = all_reference_kl[batch_size:]
        policy_chosen_logps = all_policy_logps[:batch_size].detach()
        policy_rejected_logps = all_policy_logps[batch_size:].detach()

        pad_token_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else self.tokenizer.eos_token_id
        if pad_token_id is None:
            raise ValueError("tokenizer must define pad_token_id or eos_token_id")

        if "prompt" not in batch:
            raise KeyError('btdpo requires batch["prompt"] to construct candidate-conditioned policy inputs')

        prompts = batch["prompt"]
        chosen_responses = batch.get("chosen_response_only", batch["chosen"])
        rejected_responses = batch.get("rejected_response_only", batch["rejected"])

        def get_question_text(prompt):
            prompt = str(prompt)
            return prompt.rsplit("<A>", 1)[0] if "<A>" in prompt else prompt

        def get_response_text(response):
            response = str(response).strip()
            return response.rsplit(">", 1)[-1].strip() if ">" in response else response

        chosen_belief_input_ids_list = []
        chosen_belief_attention_mask_list = []
        chosen_belief_labels_list = []
        rejected_belief_input_ids_list = []
        rejected_belief_attention_mask_list = []
        rejected_belief_labels_list = []

        for sample_index in range(batch_size):
            question_text = get_question_text(prompts[sample_index])
            chosen_response_ids = self.tokenizer.encode(get_response_text(chosen_responses[sample_index]), add_special_tokens=False)
            rejected_response_ids = self.tokenizer.encode(get_response_text(rejected_responses[sample_index]), add_special_tokens=False)
            candidate_prompt_ids = []

            for belief_index in range(num_beliefs):
                belief_prompt = belief_prompt_template.format(
                    question=question_text,
                    belief_index=belief_index,
                    belief_probability=float(initial_belief[sample_index, belief_index].item()),
                )
                prompt_ids = self.tokenizer.encode(belief_prompt, add_special_tokens=False)
                if len(prompt_ids) > max_prompt_length:
                    prompt_ids = prompt_ids[-max_prompt_length:]
                candidate_prompt_ids.append(prompt_ids)

            longest_prompt_length = max(len(prompt_ids) for prompt_ids in candidate_prompt_ids)
            if longest_prompt_length >= max_length:
                candidate_prompt_ids = [prompt_ids[-max(max_length - 1, 1):] for prompt_ids in candidate_prompt_ids]
                longest_prompt_length = max(len(prompt_ids) for prompt_ids in candidate_prompt_ids)

            available_response_length = max(max_length - longest_prompt_length, 1)
            chosen_response_ids = chosen_response_ids[:available_response_length]
            rejected_response_ids = rejected_response_ids[:available_response_length]

            chosen_sample_input_ids = []
            chosen_sample_attention_mask = []
            chosen_sample_labels = []
            rejected_sample_input_ids = []
            rejected_sample_attention_mask = []
            rejected_sample_labels = []

            for prompt_ids in candidate_prompt_ids:
                chosen_ids = prompt_ids + chosen_response_ids
                rejected_ids = prompt_ids + rejected_response_ids
                chosen_sample_input_ids.append(chosen_ids)
                chosen_sample_attention_mask.append([1] * len(chosen_ids))
                chosen_sample_labels.append([-100] * len(prompt_ids) + chosen_response_ids)
                rejected_sample_input_ids.append(rejected_ids)
                rejected_sample_attention_mask.append([1] * len(rejected_ids))
                rejected_sample_labels.append([-100] * len(prompt_ids) + rejected_response_ids)

            chosen_belief_input_ids_list.append(chosen_sample_input_ids)
            chosen_belief_attention_mask_list.append(chosen_sample_attention_mask)
            chosen_belief_labels_list.append(chosen_sample_labels)
            rejected_belief_input_ids_list.append(rejected_sample_input_ids)
            rejected_belief_attention_mask_list.append(rejected_sample_attention_mask)
            rejected_belief_labels_list.append(rejected_sample_labels)

        def pad_belief_sequences(sequences, pad_value):
            belief_batch_size = len(sequences)
            belief_count = len(sequences[0])
            sequence_length = max(len(sequence) for sample in sequences for sequence in sample)
            output = torch.full((belief_batch_size, belief_count, sequence_length), pad_value, device=device, dtype=torch.long)

            for sample_index, sample in enumerate(sequences):
                if len(sample) != belief_count:
                    raise ValueError(f"All samples must contain {belief_count} candidate beliefs, got {len(sample)}")
                for belief_index, sequence in enumerate(sample):
                    sequence_tensor = torch.tensor(sequence, device=device, dtype=torch.long)
                    output[sample_index, belief_index, :sequence_tensor.shape[0]] = sequence_tensor

            return output

        chosen_belief_input_ids = pad_belief_sequences(chosen_belief_input_ids_list, pad_token_id)
        chosen_belief_attention_mask = pad_belief_sequences(chosen_belief_attention_mask_list, 0)
        chosen_belief_labels = pad_belief_sequences(chosen_belief_labels_list, -100)
        rejected_belief_input_ids = pad_belief_sequences(rejected_belief_input_ids_list, pad_token_id)
        rejected_belief_attention_mask = pad_belief_sequences(rejected_belief_attention_mask_list, 0)
        rejected_belief_labels = pad_belief_sequences(rejected_belief_labels_list, -100)

        belief_sequence_length = max(chosen_belief_input_ids.shape[-1], rejected_belief_input_ids.shape[-1])
        chosen_belief_input_ids = F.pad(chosen_belief_input_ids, (0, belief_sequence_length - chosen_belief_input_ids.shape[-1]), value=pad_token_id)
        chosen_belief_attention_mask = F.pad(chosen_belief_attention_mask, (0, belief_sequence_length - chosen_belief_attention_mask.shape[-1]), value=0)
        chosen_belief_labels = F.pad(chosen_belief_labels, (0, belief_sequence_length - chosen_belief_labels.shape[-1]), value=-100)
        rejected_belief_input_ids = F.pad(rejected_belief_input_ids, (0, belief_sequence_length - rejected_belief_input_ids.shape[-1]), value=pad_token_id)
        rejected_belief_attention_mask = F.pad(rejected_belief_attention_mask, (0, belief_sequence_length - rejected_belief_attention_mask.shape[-1]), value=0)
        rejected_belief_labels = F.pad(rejected_belief_labels, (0, belief_sequence_length - rejected_belief_labels.shape[-1]), value=-100)

        all_belief_input_ids = torch.cat([chosen_belief_input_ids, rejected_belief_input_ids], dim=0)
        all_belief_attention_mask = torch.cat([chosen_belief_attention_mask, rejected_belief_attention_mask], dim=0)
        all_belief_labels = torch.cat([chosen_belief_labels, rejected_belief_labels], dim=0)

        def get_policy_belief_token_logps(candidate_input_ids, candidate_attention_mask, candidate_labels):
            candidate_batch_size, candidate_count, candidate_length = candidate_input_ids.shape
            flat_input_ids = candidate_input_ids.reshape(candidate_batch_size * candidate_count, candidate_length)
            flat_attention_mask = candidate_attention_mask.reshape(candidate_batch_size * candidate_count, candidate_length)
            flat_labels = candidate_labels.reshape(candidate_batch_size * candidate_count, candidate_length)
            flat_response_mask = flat_labels[:, 1:] != -100
            max_response_length = int(flat_response_mask.sum(dim=-1).max().item())

            if max_response_length <= 0:
                raise ValueError("Belief-conditioned inputs do not contain valid response tokens")

            compressed_token_logps = torch.zeros(candidate_batch_size * candidate_count, max_response_length, device=device, dtype=torch.float32)
            compressed_token_mask = torch.zeros(candidate_batch_size * candidate_count, max_response_length, device=device, dtype=torch.bool)

            policy_was_training = policy.training
            policy.eval()

            try:
                with torch.inference_mode():
                    for start in range(0, flat_input_ids.shape[0], belief_forward_chunk_size):
                        end = min(start + belief_forward_chunk_size, flat_input_ids.shape[0])
                        chunk_input_ids = flat_input_ids[start:end]
                        chunk_attention_mask = flat_attention_mask[start:end]
                        chunk_labels = flat_labels[start:end, 1:]
                        chunk_token_mask = chunk_labels != -100
                        safe_labels = chunk_labels.masked_fill(~chunk_token_mask, 0)

                        belief_policy_outputs = policy(chunk_input_ids, attention_mask=chunk_attention_mask, return_dict=True, use_cache=False)
                        belief_policy_logits = belief_policy_outputs.logits[:, :-1, :].float()
                        token_logps = F.log_softmax(belief_policy_logits, dim=-1).gather(dim=-1, index=safe_labels.unsqueeze(-1)).squeeze(-1)

                        for local_index in range(end - start):
                            flat_index = start + local_index
                            valid_token_logps = token_logps[local_index][chunk_token_mask[local_index]]
                            valid_response_length = valid_token_logps.shape[0]

                            if valid_response_length > 0:
                                compressed_token_logps[flat_index, :valid_response_length] = valid_token_logps
                                compressed_token_mask[flat_index, :valid_response_length] = True

                        del belief_policy_outputs, belief_policy_logits, token_logps, safe_labels, chunk_labels, chunk_token_mask
            finally:
                if policy_was_training:
                    policy.train()

            belief_token_logps = compressed_token_logps.view(candidate_batch_size, candidate_count, max_response_length)
            belief_token_mask = compressed_token_mask.view(candidate_batch_size, candidate_count, max_response_length)

            return belief_token_logps, belief_token_mask

        def jensen_shannon_divergence(target_probs, candidate_logps):
            target_probs = target_probs.clamp_min(belief_eps)
            target_probs = target_probs / target_probs.sum(dim=-1, keepdim=True).clamp_min(belief_eps)
            target_logps = target_probs.log()

            candidate_logps = candidate_logps - torch.logsumexp(candidate_logps, dim=-1, keepdim=True)
            candidate_probs = candidate_logps.exp().clamp_min(belief_eps)
            candidate_probs = candidate_probs / candidate_probs.sum(dim=-1, keepdim=True).clamp_min(belief_eps)
            candidate_logps = candidate_probs.log()

            mixture_probs = 0.5 * (target_probs + candidate_probs)
            mixture_probs = mixture_probs.clamp_min(belief_eps)
            mixture_probs = mixture_probs / mixture_probs.sum(dim=-1, keepdim=True).clamp_min(belief_eps)
            mixture_logps = mixture_probs.log()

            target_kl = (target_probs * (target_logps - mixture_logps)).sum(dim=-1)
            candidate_kl = (candidate_probs * (candidate_logps - mixture_logps)).sum(dim=-1)

            return 0.5 * (target_kl + candidate_kl)

        def compute_policy_belief_gain(belief_token_logps, belief_token_mask, prior_belief, target_belief_distribution):
            if belief_token_logps.ndim != 3:
                raise ValueError(f"belief_token_logps must have shape [B, K, T], got {belief_token_logps.shape}")

            if belief_token_mask.shape != belief_token_logps.shape:
                raise ValueError(f"belief_token_mask must have shape {belief_token_logps.shape}, got {belief_token_mask.shape}")

            if prior_belief.shape != belief_token_logps.shape[:2]:
                raise ValueError(f"prior_belief must have shape {belief_token_logps.shape[:2]}, got {prior_belief.shape}")

            if target_belief_distribution.shape != belief_token_logps.shape[:2]:
                raise ValueError(f"target_belief_distribution must have shape {belief_token_logps.shape[:2]}, got {target_belief_distribution.shape}")

            prior_belief = prior_belief.to(device=belief_token_logps.device, dtype=torch.float32)
            target_belief_distribution = target_belief_distribution.to(device=belief_token_logps.device, dtype=torch.float32)

            prior_belief = prior_belief.clamp_min(belief_eps)
            prior_belief = prior_belief / prior_belief.sum(dim=-1, keepdim=True).clamp_min(belief_eps)
            target_belief_distribution = target_belief_distribution.clamp_min(belief_eps)
            target_belief_distribution = target_belief_distribution / target_belief_distribution.sum(dim=-1, keepdim=True).clamp_min(belief_eps)

            posterior_belief_logps = prior_belief.log()
            response_token_mask = belief_token_mask.bool().all(dim=1)
            current_js = jensen_shannon_divergence(target_belief_distribution, posterior_belief_logps)
            initial_js = current_js
            token_gains = []
            token_discriminativeness = []
            information_gate = []

            for token_index in range(belief_token_logps.shape[-1]):
                valid_token = response_token_mask[:, token_index]
                token_log_likelihood = belief_token_logps[:, :, token_index].float()

                next_belief_logps = posterior_belief_logps + token_log_likelihood / belief_temperature
                next_belief_logps = next_belief_logps - torch.logsumexp(next_belief_logps, dim=-1, keepdim=True)
                next_belief_logps = torch.where(valid_token.unsqueeze(-1), next_belief_logps, posterior_belief_logps)

                next_js = jensen_shannon_divergence(target_belief_distribution, next_belief_logps)
                token_gain = (current_js - next_js) * valid_token.to(next_js.dtype)

                token_gains.append(token_gain)
                token_discriminativeness.append(token_log_likelihood.var(dim=-1, unbiased=False) * valid_token.to(token_log_likelihood.dtype))
                information_gate.append(valid_token.to(torch.float32))

                posterior_belief_logps = next_belief_logps
                current_js = torch.where(valid_token, next_js, current_js)

            belief_token_gain = torch.stack(token_gains, dim=-1) if token_gains else torch.zeros(belief_token_logps.shape[0], 0, device=device, dtype=torch.float32)
            token_discriminativeness = torch.stack(token_discriminativeness, dim=-1) if token_discriminativeness else torch.zeros_like(belief_token_gain)
            information_gate = torch.stack(information_gate, dim=-1) if information_gate else torch.zeros_like(belief_token_gain)
            belief_gain = belief_token_gain.sum(dim=-1)

            posterior_belief = posterior_belief_logps.exp()
            posterior_belief = posterior_belief / posterior_belief.sum(dim=-1, keepdim=True).clamp_min(belief_eps)

            final_js = jensen_shannon_divergence(target_belief_distribution, posterior_belief_logps)
            valid_token_count = response_token_mask.sum(dim=-1).clamp_min(1)
            candidate_logps_std = belief_token_logps.float().std(dim=1, unbiased=False)
            option_logps_std = (candidate_logps_std * response_token_mask.to(candidate_logps_std.dtype)).sum(dim=-1) / valid_token_count.to(candidate_logps_std.dtype)

            diagnostics = {
                "raw_belief_gain": belief_gain.detach(),
                "valid_token_count": valid_token_count.detach().float(),
                "information_gate": information_gate.detach(),
                "token_discriminativeness": token_discriminativeness.detach(),
                "option_logps_std": option_logps_std.detach(),
                "initial_js": initial_js.detach(),
                "final_js": final_js.detach(),
                "js_reduction": (initial_js - final_js).detach(),
            }

            return belief_gain, belief_token_gain, posterior_belief, diagnostics

        all_belief_token_logps, all_belief_token_mask = get_policy_belief_token_logps(
            all_belief_input_ids,
            all_belief_attention_mask,
            all_belief_labels,
        )

        all_initial_belief = torch.cat(
            [initial_belief, initial_belief],
            dim=0,
        )
        all_preferred_belief_target = torch.cat(
            [preferred_belief_target, preferred_belief_target],
            dim=0,
        )

        all_belief_gain, all_belief_token_gain, all_posterior_belief, belief_diagnostics = compute_policy_belief_gain(
            belief_token_logps=all_belief_token_logps,
            belief_token_mask=all_belief_token_mask,
            prior_belief=all_initial_belief,
            target_belief_distribution=all_preferred_belief_target,
        )
        belief_diagnostics["preferred_belief_indices"] = torch.cat(
            [preferred_belief_indices, preferred_belief_indices],
            dim=0,
        ).detach()

        chosen_belief_gain = all_belief_gain[:batch_size]
        rejected_belief_gain = all_belief_gain[batch_size:]
        chosen_belief_token_gain = all_belief_token_gain[:batch_size]
        rejected_belief_token_gain = all_belief_token_gain[batch_size:]
        chosen_posterior_belief = all_posterior_belief[:batch_size]
        rejected_posterior_belief = all_posterior_belief[batch_size:]

        return (
            chosen_logps_margin,
            rejected_logps_margin,
            chosen_reference_kl,
            rejected_reference_kl,
            chosen_belief_gain,
            rejected_belief_gain,
            policy_chosen_logps,
            policy_rejected_logps,
            chosen_belief_token_gain,
            rejected_belief_token_gain,
            chosen_posterior_belief,
            rejected_posterior_belief,
            belief_diagnostics,
            CE_losses,
            JS_divergence,
            cls_sum,
            policy_logps_belief,
        )
        
        
    def concatenated_forward_with_embeddings(self, model: nn.Module, batch: Dict[str, Union[List, torch.LongTensor]], exclude_belief: bool = False):
        """
        Concatenated forward that also returns input embeddings.

        Important for FSDP:
        Do NOT call model.get_input_embeddings()(input_ids) directly.
        That may bypass FSDP parameter materialization and cause:

            RuntimeError: tensor has a non-zero number of elements,
            but its data is not allocated yet.

        Instead, register a forward hook on the embedding module and then
        call the full model normally with input_ids.
        """

        if not exclude_belief:
            concatenated_batch = concatenated_inputs(batch)
        else:
            concatenated_batch = concatenated_inputs_exclude_belief(batch, self.tokenizer)

        input_ids = concatenated_batch['concatenated_input_ids']
        attention_mask = concatenated_batch['concatenated_attention_mask']
        labels = concatenated_batch['concatenated_labels']

        embedding_cache = {}

        def embedding_forward_hook(module, inputs, output):
            # output shape: [2B, seq_len, hidden_dim]
            embedding_cache["embeddings"] = output

        # Get embedding module.
        # Usually this works for HF models and FSDP-wrapped models.
        embedding_layer = model.get_input_embeddings()

        hook_handle = embedding_layer.register_forward_hook(embedding_forward_hook)

        try:
            # Important:
            # Call the full model normally.
            # This lets FSDP all-gather/materialize parameters correctly.
            outputs = model(input_ids, attention_mask=attention_mask)
        finally:
            hook_handle.remove()

        if hasattr(outputs, "logits"):
            all_logits = outputs.logits.to(torch.float32)
        elif isinstance(outputs, dict):
            all_logits = outputs["logits"].to(torch.float32)
        else:
            raise ValueError(
                f"Unsupported model output type: {type(outputs)}"
            )

        if "embeddings" not in embedding_cache:
            raise RuntimeError(
                "Failed to capture input embeddings from embedding forward hook."
            )

        model_embeddings = embedding_cache["embeddings"]

        all_logps = _get_batch_logps(all_logits, labels, average_log_prob=False)

        batch_size = batch['chosen_input_ids'].shape[0]

        chosen_logps = all_logps[:batch_size]
        rejected_logps = all_logps[batch_size:]

        # mask for WDPO penalty
        # shape: [2B, seq_len]
        wdpo_loss_mask = labels != -100

        return (chosen_logps, rejected_logps, model_embeddings, wdpo_loss_mask)

    def kto_loss(self,
        policy_chosen_logps: torch.FloatTensor,
        policy_rejected_logps: torch.FloatTensor,
        policy_KL_logps: torch.FloatTensor,
        reference_chosen_logps: torch.FloatTensor,
        reference_rejected_logps: torch.FloatTensor,
        reference_KL_logps: torch.FloatTensor,
        *args,
        ) -> Tuple[torch.FloatTensor, torch.FloatTensor, torch.FloatTensor, torch.FloatTensor]:  # Fixed return type
        """Compute the Kahneman-Tversky loss for a batch of policy and reference model log probabilities."""

        KL_rewards = policy_KL_logps.sum(-1) - reference_KL_logps.sum(-1)
        KL = all_gather_if_needed(KL_rewards.detach(), self.rank, self.world_size).mean().clamp(min=0)
        # Desirable case
        if policy_chosen_logps.shape[0] != 0:
            chosen_rewards = (policy_chosen_logps.sum(-1) - reference_chosen_logps.sum(-1))
            chosen_losses = self.config.loss.desirable_weight * (1 - F.sigmoid(self.config.loss.beta * (chosen_rewards - KL)))
        else:
            chosen_losses = torch.empty(0, device=policy_chosen_logps.device, dtype=policy_chosen_logps.dtype)
            chosen_rewards = torch.empty(0, device=policy_chosen_logps.device, dtype=policy_chosen_logps.dtype)

        # Undesirable case
        if policy_rejected_logps.shape[0] != 0:
            rejected_rewards = (policy_rejected_logps.sum(-1) - reference_rejected_logps.sum(-1))
            rejected_losses = self.config.loss.undesirable_weight * (1 - F.sigmoid(self.config.loss.beta * (KL - rejected_rewards)))
        else:
            rejected_losses = torch.empty(0, device=policy_rejected_logps.device, dtype=policy_rejected_logps.dtype)
            rejected_rewards = torch.empty(0, device=policy_rejected_logps.device, dtype=policy_rejected_logps.dtype)

        losses = torch.cat((chosen_losses, rejected_losses), dim=0)
        
        return losses, chosen_rewards.detach(), rejected_rewards.detach(), KL.detach()

    def kto_forward(self, model: nn.Module, batch: Dict[str, Union[List, torch.LongTensor]], use_cache: bool=False) -> Tuple[torch.FloatTensor, torch.FloatTensor, torch.FloatTensor]:
        """Run the given model on the given batch of inputs.
        
        Args:
            - model: the model to use for the forward pass
            - batch: the microbatch (should have the input ids, attention mask, and labels)
            - use_cache: if true, can get cached logprobs instead

        Returns:
            chosen_logps: log probabilities of chosen examples
            rejected_logps: log probabilities of rejected examples
            KL_logps: log probabilities of the unmatched y'|x (used to estimate the KL divergence between policy and reference)
        """
        # with self.accelerator.autocast():
        with torch.no_grad():
            if use_cache:
                KL_logps = model(batch[f'KL_combined_input_ids']).to(self.policy_dtype)
            else:
                KL_logits = model(
                    batch[f'KL_combined_input_ids'],
                    attention_mask=batch[f'KL_combined_attention_mask']
                ).logits.to(self.policy_dtype)

                KL_logps = kto_get_batch_logps(KL_logits, batch[f'KL_labels'])

        if use_cache:
            target_logps = model(batch[f'target_combined_input_ids']).to(self.policy_dtype)
        else:
            target_logits = model(
                batch[f'target_combined_input_ids'],
                attention_mask=batch[f'target_combined_attention_mask']
            ).logits.to(self.policy_dtype)

            target_logps = kto_get_batch_logps(target_logits, batch[f'target_labels'])

        assert target_logps.shape[0] == len(batch['status'])
        chosen_idx = [i for i in range(target_logps.shape[0]) if batch['status'][i] == 'chosen']
        rejected_idx = [i for i in range(target_logps.shape[0]) if batch['status'][i] == 'rejected']
        chosen_logps = target_logps[chosen_idx, ...]
        rejected_logps = target_logps[rejected_idx, ...]

        return chosen_logps, rejected_logps, KL_logps
    
    def get_batch_metrics(self, batch: Dict[str, Union[List, torch.LongTensor]], loss_config: DictConfig, train=True, eval_name: str = 'train'):
        """Compute the SFT or DPO loss and other metrics for the given batch of inputs."""

        metrics = {}
        train_test = 'train' if train else eval_name

        if loss_config.name in {'dpo', 'ipo', 'cdpo'}:
            with torch.no_grad():
                policy_chosen_logits = self.policy(batch['chosen_input_ids'], attention_mask=batch['chosen_attention_mask']).logits.to(torch.float32)
                CE_losses, JS_divergence, cls_sum = _CE_loss(batch, policy_chosen_logits, self.tokenizer)
            
            if loss_config.name == 'cdpo':
                policy_chosen_logps, policy_rejected_logps = self.concatenated_forward(self.policy, batch, exclude_belief=True)
            else:
                policy_chosen_logps, policy_rejected_logps = self.concatenated_forward(self.policy, batch)
            
            with torch.no_grad():
                if loss_config.name == 'cdpo':
                    reference_chosen_logps, reference_rejected_logps = self.concatenated_forward(self.reference_model, batch, exclude_belief=True)
                else:
                    print("reference model device", next(self.reference_model.parameters()).device)
                    reference_chosen_logps, reference_rejected_logps = self.concatenated_forward(self.reference_model, batch)

            if loss_config.name == 'dpo' or loss_config.name == 'cdpo':
                loss_kwargs = {'beta': loss_config.beta, 'reference_free': loss_config.reference_free, 'label_smoothing': loss_config.label_smoothing, 'ipo': False}
            elif loss_config.name == 'ipo':
                loss_kwargs = {'beta': loss_config.beta, 'ipo': True}
            else:
                raise ValueError(f'unknown loss {loss_config.name}')

            losses, chosen_rewards, rejected_rewards = preference_loss(
                policy_chosen_logps, policy_rejected_logps, reference_chosen_logps, reference_rejected_logps, **loss_kwargs)

            # losses, chosen_rewards, rejected_rewards, chosen_rewards_majority, rejected_rewards_majority, chosen_rewards_minority, rejected_rewards_minority = preference_loss_majority(batch, policy_chosen_logps, policy_rejected_logps, reference_chosen_logps, reference_rejected_logps, **loss_kwargs)

            reward_accuracies = (chosen_rewards > rejected_rewards).float()

            chosen_rewards = all_gather_if_needed(chosen_rewards, self.rank, self.world_size)
            rejected_rewards = all_gather_if_needed(rejected_rewards, self.rank, self.world_size)
            reward_accuracies = all_gather_if_needed(reward_accuracies, self.rank, self.world_size)
            
            policy_rejected_logps = all_gather_if_needed(policy_rejected_logps.detach(), self.rank, self.world_size)
            
            metrics[f'rewards_{train_test}/chosen'] = chosen_rewards.detach().cpu().numpy().tolist()
            metrics[f'rewards_{train_test}/rejected'] = rejected_rewards.detach().cpu().numpy().tolist()
            metrics[f'rewards_{train_test}/accuracies'] = reward_accuracies.detach().cpu().numpy().tolist()
            metrics[f'rewards_{train_test}/margins'] = (chosen_rewards - rejected_rewards).detach().cpu().numpy().tolist()
            metrics[f'logps_{train_test}/chosen'] = policy_chosen_logps.detach().cpu().numpy().tolist()
            metrics[f'logps_{train_test}/rejected'] = policy_rejected_logps.detach().cpu().numpy().tolist()

        elif loss_config.name == 'sft':
            policy_chosen_logits = self.policy(batch['chosen_input_ids'], attention_mask=batch['chosen_attention_mask']).logits.to(torch.float32)
            policy_chosen_logps = _get_batch_logps(policy_chosen_logits, batch['chosen_labels'], average_log_prob=True)
            CE_losses, JS_divergence, cls_sum = _CE_loss(batch, policy_chosen_logits, self.tokenizer)
            losses = -policy_chosen_logps
        
        elif loss_config.name == 'mft':
            policy_chosen_logits = self.policy(batch['chosen_input_ids'], attention_mask=batch['chosen_attention_mask']).logits.to(torch.float32)
            policy_chosen_logps = _get_batch_logps_belief(batch, policy_chosen_logits, batch['chosen_labels'], tokenizer= self.tokenizer, average_log_prob=False)
            
            CE_losses, JS_divergence, cls_sum = _CE_loss(batch, policy_chosen_logits, self.tokenizer)
            policy_logps_belief = _get_batch_logps_belief(batch, policy_chosen_logits, batch['chosen_labels'], self.tokenizer, average_log_prob=True)
            policy_logps_belief = all_gather_if_needed(policy_logps_belief.detach(), self.rank, self.world_size)
            losses = CE_losses - policy_logps_belief
            metrics[f'logps_{train_test}/chosen-belief'] = policy_logps_belief.detach().cpu().numpy().tolist()
        
        elif loss_config.name == 'gdpo':
            policy_chosen_logits = self.policy(batch['chosen_input_ids'], attention_mask=batch['chosen_attention_mask']).logits.to(torch.float32)
            CE_losses, JS_divergence, cls_sum = _CE_loss(batch, policy_chosen_logits, self.tokenizer)
            policy_logps_belief = _get_batch_logps_belief(batch, policy_chosen_logits, batch['chosen_labels'], self.tokenizer, average_log_prob=True)

            # calculate the dpo loss
            policy_chosen_logps, policy_rejected_logps = self.concatenated_forward(self.policy, batch, exclude_belief=False)
            
            with torch.no_grad():
                reference_chosen_logps, reference_rejected_logps = self.concatenated_forward(self.reference_model, batch, exclude_belief=False)
            loss_kwargs = {'beta': loss_config.beta, 'reference_free': loss_config.reference_free, 'label_smoothing': loss_config.label_smoothing, 'ipo': False}

            dpo_losses, chosen_rewards, rejected_rewards = preference_loss(
                policy_chosen_logps, policy_rejected_logps, reference_chosen_logps, reference_rejected_logps, **loss_kwargs)

            reward_accuracies = (chosen_rewards > rejected_rewards).float()

            chosen_rewards = all_gather_if_needed(chosen_rewards, self.rank, self.world_size)
            rejected_rewards = all_gather_if_needed(rejected_rewards, self.rank, self.world_size)
            reward_accuracies = all_gather_if_needed(reward_accuracies, self.rank, self.world_size)

            policy_chosen_logps = all_gather_if_needed(policy_chosen_logps.detach(), self.rank, self.world_size)
            policy_rejected_logps = all_gather_if_needed(policy_rejected_logps.detach(), self.rank, self.world_size)
            
            losses = CE_losses + dpo_losses - policy_logps_belief
            policy_logps_belief = all_gather_if_needed(policy_logps_belief.detach(), self.rank, self.world_size)
            
            metrics[f'rewards_{train_test}/chosen'] = chosen_rewards.detach().cpu().numpy().tolist()
            metrics[f'rewards_{train_test}/rejected'] = rejected_rewards.detach().cpu().numpy().tolist()
            metrics[f'rewards_{train_test}/accuracies'] = reward_accuracies.detach().cpu().numpy().tolist()
            metrics[f'rewards_{train_test}/margins'] = (chosen_rewards - rejected_rewards).detach().cpu().numpy().tolist()
            metrics[f'logps_{train_test}/chosen'] = policy_chosen_logps.detach().cpu().numpy().tolist()
            metrics[f'logps_{train_test}/rejected'] = policy_rejected_logps.detach().cpu().numpy().tolist()
            metrics[f'logps_{train_test}/chosen-belief'] = policy_logps_belief.detach().cpu().numpy().tolist()
            
        
        
        elif loss_config.name == 'btdpo':
            
            (
                chosen_logps_margin,
                rejected_logps_margin,
                chosen_reference_kl,
                rejected_reference_kl,
                chosen_belief_gain,
                rejected_belief_gain,
                policy_chosen_logps,
                policy_rejected_logps,
                chosen_belief_token_gain,
                rejected_belief_token_gain,
                chosen_posterior_belief,
                rejected_posterior_belief,
                belief_diagnostics,
                CE_losses,
                JS_divergence,
                cls_sum,
                policy_logps_belief,
            ) = self.concatenated_forward_btdpo(self.policy, self.reference_model, batch, loss_config)

            btdpo_losses, chosen_rewards, rejected_rewards = btdpo_preference_loss(
                chosen_logps_margin=chosen_logps_margin,
                rejected_logps_margin=rejected_logps_margin,
                chosen_reference_kl=chosen_reference_kl,
                rejected_reference_kl=rejected_reference_kl,
                chosen_belief_gain=chosen_belief_gain,
                rejected_belief_gain=rejected_belief_gain,
                beta=loss_config.beta,
                label_smoothing=getattr(loss_config, 'label_smoothing', 0.0),
                ipo=getattr(loss_config, 'ipo', False),
                reference_alpha=loss_config.reference_alpha,
                belief_alpha=loss_config.belief_alpha,
                if_btdpo2=getattr(loss_config, 'if_btdpo2', False),
            )


            losses = CE_losses + btdpo_losses - policy_logps_belief
            reward_accuracies = (chosen_rewards > rejected_rewards).float()

            chosen_rewards = all_gather_if_needed(chosen_rewards.detach(), self.rank, self.world_size)
            rejected_rewards = all_gather_if_needed(rejected_rewards.detach(), self.rank, self.world_size)
            reward_accuracies = all_gather_if_needed(reward_accuracies.detach(), self.rank, self.world_size)
            policy_chosen_logps = all_gather_if_needed(policy_chosen_logps.detach(), self.rank, self.world_size)
            policy_rejected_logps = all_gather_if_needed(policy_rejected_logps.detach(), self.rank, self.world_size)
            policy_logps_belief = all_gather_if_needed(policy_logps_belief.detach(), self.rank, self.world_size)

            chosen_logps_margin_gathered = all_gather_if_needed(chosen_logps_margin.detach(), self.rank, self.world_size)
            rejected_logps_margin_gathered = all_gather_if_needed(rejected_logps_margin.detach(), self.rank, self.world_size)
            chosen_reference_kl_gathered = all_gather_if_needed(chosen_reference_kl.detach(), self.rank, self.world_size)
            rejected_reference_kl_gathered = all_gather_if_needed(rejected_reference_kl.detach(), self.rank, self.world_size)
            chosen_belief_gain_gathered = all_gather_if_needed(chosen_belief_gain.detach(), self.rank, self.world_size)
            rejected_belief_gain_gathered = all_gather_if_needed(rejected_belief_gain.detach(), self.rank, self.world_size)
            chosen_posterior_belief_gathered = all_gather_if_needed(chosen_posterior_belief.detach(), self.rank, self.world_size)
            rejected_posterior_belief_gathered = all_gather_if_needed(rejected_posterior_belief.detach(), self.rank, self.world_size)
            btdpo_losses_gathered = all_gather_if_needed(btdpo_losses.detach(), self.rank, self.world_size)
            

            raw_belief_gain_gathered = all_gather_if_needed(belief_diagnostics["raw_belief_gain"], self.rank, self.world_size)
            valid_token_count_gathered = all_gather_if_needed(belief_diagnostics["valid_token_count"], self.rank, self.world_size)
            information_gate_mean_gathered = all_gather_if_needed(belief_diagnostics["information_gate"].mean(dim=-1), self.rank, self.world_size)
            token_discriminativeness_mean_gathered = all_gather_if_needed(belief_diagnostics["token_discriminativeness"].mean(dim=-1), self.rank, self.world_size)
            option_logps_std_gathered = all_gather_if_needed(belief_diagnostics["option_logps_std"], self.rank, self.world_size)

            local_batch_size = chosen_belief_gain.shape[0]

            chosen_initial_js = belief_diagnostics["initial_js"][:local_batch_size]
            rejected_initial_js = belief_diagnostics["initial_js"][local_batch_size:]
            chosen_final_js = belief_diagnostics["final_js"][:local_batch_size]
            rejected_final_js = belief_diagnostics["final_js"][local_batch_size:]
            chosen_js_reduction = belief_diagnostics["js_reduction"][:local_batch_size]
            rejected_js_reduction = belief_diagnostics["js_reduction"][local_batch_size:]

            chosen_initial_js_gathered = all_gather_if_needed(chosen_initial_js, self.rank, self.world_size)
            rejected_initial_js_gathered = all_gather_if_needed(rejected_initial_js, self.rank, self.world_size)
            chosen_final_js_gathered = all_gather_if_needed(chosen_final_js, self.rank, self.world_size)
            rejected_final_js_gathered = all_gather_if_needed(rejected_final_js, self.rank, self.world_size)
            chosen_js_reduction_gathered = all_gather_if_needed(chosen_js_reduction, self.rank, self.world_size)
            rejected_js_reduction_gathered = all_gather_if_needed(rejected_js_reduction, self.rank, self.world_size)

            metrics[f'rewards_{train_test}/chosen'] = chosen_rewards.cpu().numpy().tolist()
            metrics[f'rewards_{train_test}/rejected'] = rejected_rewards.cpu().numpy().tolist()
            metrics[f'rewards_{train_test}/accuracies'] = reward_accuracies.cpu().numpy().tolist()
            metrics[f'rewards_{train_test}/margins'] = (chosen_rewards - rejected_rewards).cpu().numpy().tolist()

            metrics[f'logps_{train_test}/chosen'] = policy_chosen_logps.cpu().numpy().tolist()
            metrics[f'logps_{train_test}/rejected'] = policy_rejected_logps.cpu().numpy().tolist()
            metrics[f'logps_{train_test}/chosen-belief'] = policy_logps_belief.float().cpu().numpy().tolist()

            metrics[f'btdpo_loss_{train_test}'] = btdpo_losses_gathered.cpu().numpy().tolist()

            metrics[f'btdpo_logps_margin_{train_test}/chosen'] = chosen_logps_margin_gathered.cpu().numpy().tolist()
            metrics[f'btdpo_logps_margin_{train_test}/rejected'] = rejected_logps_margin_gathered.cpu().numpy().tolist()
            metrics[f'btdpo_logps_margin_{train_test}/margins'] = (chosen_logps_margin_gathered - rejected_logps_margin_gathered).cpu().numpy().tolist()

            metrics[f'btdpo_reference_kl_{train_test}/chosen'] = chosen_reference_kl_gathered.cpu().numpy().tolist()
            metrics[f'btdpo_reference_kl_{train_test}/rejected'] = rejected_reference_kl_gathered.cpu().numpy().tolist()
            metrics[f'btdpo_reference_kl_{train_test}/margins'] = (chosen_reference_kl_gathered - rejected_reference_kl_gathered).cpu().numpy().tolist()

            metrics[f'btdpo_belief_gain_{train_test}/chosen'] = chosen_belief_gain_gathered.cpu().numpy().tolist()
            metrics[f'btdpo_belief_gain_{train_test}/rejected'] = rejected_belief_gain_gathered.cpu().numpy().tolist()
            metrics[f'btdpo_belief_gain_{train_test}/margins'] = (chosen_belief_gain_gathered - rejected_belief_gain_gathered).cpu().numpy().tolist()

            metrics[f'btdpo_raw_belief_gain_{train_test}'] = raw_belief_gain_gathered.cpu().numpy().tolist()
            metrics[f'btdpo_valid_token_count_{train_test}'] = valid_token_count_gathered.cpu().numpy().tolist()
            metrics[f'btdpo_information_gate_{train_test}'] = information_gate_mean_gathered.float().cpu().numpy().tolist()
            metrics[f'btdpo_token_discriminativeness_{train_test}'] = token_discriminativeness_mean_gathered.float().cpu().numpy().tolist()
            metrics[f'btdpo_option_logps_std_{train_test}'] = option_logps_std_gathered.float().cpu().numpy().tolist()

            for option_index in range(chosen_posterior_belief_gathered.shape[-1]):
                metrics[f'btdpo_posterior_belief_{train_test}/chosen_option_{option_index}'] = chosen_posterior_belief_gathered[:, option_index].cpu().numpy().tolist()
                metrics[f'btdpo_posterior_belief_{train_test}/rejected_option_{option_index}'] = rejected_posterior_belief_gathered[:, option_index].cpu().numpy().tolist()
        
            metrics[f'btdpo_initial_js_{train_test}/chosen'] = chosen_initial_js_gathered.cpu().numpy().tolist()
            metrics[f'btdpo_initial_js_{train_test}/rejected'] = rejected_initial_js_gathered.cpu().numpy().tolist()

            metrics[f'btdpo_final_js_{train_test}/chosen'] = chosen_final_js_gathered.cpu().numpy().tolist()
            metrics[f'btdpo_final_js_{train_test}/rejected'] = rejected_final_js_gathered.cpu().numpy().tolist()
            metrics[f'btdpo_final_js_{train_test}/margins'] = (rejected_final_js_gathered - chosen_final_js_gathered).cpu().numpy().tolist()

            metrics[f'btdpo_js_reduction_{train_test}/chosen'] = chosen_js_reduction_gathered.cpu().numpy().tolist()
            metrics[f'btdpo_js_reduction_{train_test}/rejected'] = rejected_js_reduction_gathered.cpu().numpy().tolist()
            metrics[f'btdpo_js_reduction_{train_test}/margins'] = (chosen_js_reduction_gathered - rejected_js_reduction_gathered).cpu().numpy().tolist()
        
        
        elif loss_config.name == 'kto':
            policy_chosen_logits = self.policy(
                batch['target_combined_input_ids'], 
                attention_mask=batch['target_combined_attention_mask'],
            ).logits.to(self.policy_dtype)

            CE_losses, JS_divergence, cls_sum = _CE_loss(batch, policy_chosen_logits, self.tokenizer)
            policy_logps_belief = _get_batch_logps_belief(batch, policy_chosen_logits, batch['target_labels'], self.tokenizer, average_log_prob=True)
            # batch = exclude_belief_from_batch(batch, self.tokenizer)
            policy_chosen_logps, policy_rejected_logps, policy_KL_logps = self.kto_forward(self.policy, batch)
            
            with torch.no_grad():
                reference_chosen_logps, reference_rejected_logps, reference_KL_logps = self.kto_forward(self.reference_model, batch)
            
            losses, chosen_rewards, rejected_rewards, KL = self.kto_loss(
                policy_chosen_logps,
                policy_rejected_logps,
                policy_KL_logps,
                reference_chosen_logps,
                reference_rejected_logps,
                reference_KL_logps,
            )
            # GDPO
            losses = losses + CE_losses - policy_logps_belief 
            
            combined_rewards = torch.cat((chosen_rewards.detach(), rejected_rewards.detach()), 0)
            combined_statuses = torch.cat((torch.ones_like(chosen_rewards), torch.zeros_like(rejected_rewards)), 0)

            all_rewards = all_gather_if_needed(combined_rewards.detach(), self.rank, self.world_size)
            all_statuses = all_gather_if_needed(combined_statuses.detach(), self.rank, self.world_size)
            all_KL = all_gather_if_needed(KL, self.rank, self.world_size)
            chosen_rewards_idx = [ i for i in range(len(all_statuses)) if all_statuses[i].item() == 1 ]
            rejected_rewards_idx = [ i for i in range(len(all_statuses)) if all_statuses[i].item() == 0 ]

            metrics[f'rewards_{train_test}/chosen'] = all_rewards[chosen_rewards_idx]
            metrics[f'rewards_{train_test}/rejected'] = all_rewards[rejected_rewards_idx]
            metrics[f'rewards_{train_test}/margins'] = torch.Tensor([(all_rewards[chosen_rewards_idx].mean().nan_to_num(0) - all_rewards[rejected_rewards_idx].mean().nan_to_num(0)).item()])
            metrics[f'rewards_{train_test}/KL_estimate'] = all_KL
            # del policy_chosen_logps, policy_rejected_logps, policy_KL_logps, reference_chosen_logps, reference_rejected_logps, reference_KL_logps
            # del combined_rewards, combined_statuses, all_rewards, all_statuses, chosen_rewards_idx, rejected_rewards_idx, all_KL
        CE_losses = all_gather_if_needed(CE_losses.detach(), self.rank, self.world_size)
        JS_divergence = all_gather_if_needed(JS_divergence.detach(), self.rank, self.world_size)
        CLS_Sum = all_gather_if_needed(cls_sum.detach(), self.rank, self.world_size)
        # policy_chosen_logps = all_gather_if_needed(-policy_chosen_logps.detach(), self.rank, self.world_size)
        # metrics[f'logps_{train_test}/chosen'] = policy_chosen_logps.cpu().numpy().tolist()
        all_devices_losses = all_gather_if_needed(losses.detach(), self.rank, self.world_size)
        metrics[f'KL_losses_{train_test}'] = CE_losses.cpu().numpy().tolist()
        metrics[f'JS_divergence_{train_test}'] = JS_divergence.cpu().numpy().tolist()
        metrics[f'CLS_Sum_{train_test}'] = CLS_Sum.cpu().numpy().tolist()
        metrics[f'loss/{train_test}'] = all_devices_losses.float().cpu().numpy().tolist()
        return losses.mean(), metrics
    
    def remove_directory_safely(path):
        if dist.is_initialized():
            dist.barrier()  # Synchronize all processes before deletion

        if os.path.exists(path):
            try:
                shutil.rmtree(path)
            except FileNotFoundError as e:
                rank0_print(f"Warning: File not found during deletion - {e}")
        else:
            rank0_print(f"Directory {path} not found. Skipping deletion.")

    def train(self):
        """Begin either SFT or DPO training, with periodic evaluation."""

        rank0_print(f'Using {self.config.optimizer} optimizer')
        self.optimizer = getattr(torch.optim, self.config.optimizer)(self.policy.parameters(), lr=self.config.lr)
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda=lambda step: min(1.0, (step + 1) / (self.config.warmup_steps + 1)))
    
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        random.seed(self.seed)

        if self.config.loss.name in {'dpo', 'ipo', 'gdpo', 'btdpo', 'cdpo','kto'}:
            self.reference_model.eval()

        self.example_counter = 0
        self.batch_counter = 0
        last_log = None
        
        best_eval_metric = None
        patience_counter = 0
        best_model_path = None
        for batch in self.train_iterator:
            #### BEGIN EVALUATION ####
            if self.example_counter % self.config.eval_every == 0 and (self.example_counter > 0 or self.config.do_first_eval):
                # rank0_print(f'Running evaluation after {self.example_counter} train examples')
                # self.policy.eval()

                all_eval_metrics = defaultdict(list)
                
                ##############################################
                if self.config.sample_during_eval:
                    all_policy_samples, all_reference_samples = [], []
                    policy_text_table = []
                    reference_text_table = [] if self.config.loss.name in {'dpo', 'ipo', 'gdpo', 'btdpo', 'cdpo', 'kto'} else None
                ##############################################
                
                for eval_batch in (tqdm.tqdm(self.eval_batches, desc='Computing eval metrics') if self.rank == 0 else self.eval_batches):
                    local_eval_batch = slice_and_move_batch_for_device(eval_batch, self.rank, self.world_size, self.rank)
                    with torch.no_grad():
                        _, eval_metrics = self.get_batch_metrics(local_eval_batch, self.config.loss, train=False, eval_name='eval')

                    for k, v in eval_metrics.items():
                        # print(k, v)
                        # 确保 v 是列表
                        if not isinstance(v, list):
                            v = [v] # 如果是单个数值，包装成列表

                        all_eval_metrics[k].extend(v)
                # for eval_batch in (tqdm.tqdm(self.eval_batches_0, desc='Computing eval_0 metrics') if self.rank==0 else self.eval_batches_0):
                #     local_eval_batch = slice_and_move_batch_for_device(eval_batch, self.rank, self.world_size, self.rank)
                #     with torch.no_grad():
                #         _, eval_metrics = self.get_batch_metrics(local_eval_batch, self.config.loss, train=False, eval_name='eval_0')

                #     for k, v in eval_metrics.items():
                #         all_eval_metrics[k].extend(v)
                # for eval_batch in (tqdm.tqdm(self.eval_batches_1, desc='Computing eval_1 metrics') if self.rank==0 else self.eval_batches_1):
                #     local_eval_batch = slice_and_move_batch_for_device(eval_batch, self.rank, self.world_size, self.rank)
                #     with torch.no_grad():
                #         _, eval_metrics = self.get_batch_metrics(local_eval_batch, self.config.loss, train=False, eval_name='eval_1')

                #     for k, v in eval_metrics.items():
                #         all_eval_metrics[k].extend(v)
                # for eval_batch in (tqdm.tqdm(self.eval_batches_2, desc='Computing eval_2 metrics') if self.rank==0 else self.eval_batches_2):
                #     local_eval_batch = slice_and_move_batch_for_device(eval_batch, self.rank, self.world_size, self.rank)
                #     with torch.no_grad():
                #         _, eval_metrics = self.get_batch_metrics(local_eval_batch, self.config.loss, train=False, eval_name='eval_2')

                #     for k, v in eval_metrics.items():
                #         all_eval_metrics[k].extend(v)


                if self.config.sample_during_eval:
                    if self.config.n_eval_model_samples < self.config.eval_batch_size:
                        rank0_print(f'Warning: n_eval_model_samples ({self.config.n_eval_model_samples}) < eval_batch_size ({self.config.eval_batch_size}). Sampling from the first complete eval batch of prompts.')
                        sample_batches = self.eval_batches[:1]
                    else:
                        n_sample_batches = self.config.n_eval_model_samples // self.config.eval_batch_size
                        sample_batches = self.eval_batches[:n_sample_batches]
                    for eval_batch in (tqdm.tqdm(sample_batches, desc='Generating samples...') if self.rank == 0 else sample_batches):
                        local_eval_batch = slice_and_move_batch_for_device(eval_batch, self.rank, self.world_size, self.rank)
                        policy_samples, reference_samples = self.get_batch_samples(local_eval_batch)

                        all_policy_samples.extend(policy_samples)
                        all_reference_samples.extend(reference_samples)

                        ##############################################
                        for prompt, sample in zip(eval_batch['prompt'], policy_samples):
                            policy_text_table.append({
                            "step": self.example_counter,
                            "prompt": prompt,
                            "sample": sample,
                        })

                        if self.config.loss.name in {'dpo', 'ipo', 'gdpo', 'btdpo', 'cdpo', 'kto'}:
                            for prompt, sample in zip(eval_batch['prompt'], reference_samples):
                                reference_text_table.append({
                                    "step": self.example_counter,
                                    "prompt": prompt,
                                    "sample": sample,
                                })     
                        ##############################################

                mean_eval_metrics = {k: sum(v) / len(v) for k, v in all_eval_metrics.items()}
                rank0_print(f'eval after {self.example_counter}: {formatted_dict(mean_eval_metrics)}')
                if self.config.sample_during_eval:                    
                    rank0_print(json.dumps(all_policy_samples[:10], indent=2))
                    if self.config.loss.name in {'dpo', 'ipo','gdpo', 'btdpo', 'cdpo','kto'}:
                        rank0_print(json.dumps(all_reference_samples[:10], indent=2))

                ##############################################
                if self.config.swanlab.enabled and self.rank == 0:
                    log_dict = dict(mean_eval_metrics)

                    if self.config.sample_during_eval:
                        log_dict["policy_samples"] = policy_text_table
                        if self.config.sample_during_eval and reference_text_table is not None:
                            log_dict["reference_samples"] = reference_text_table

                    try:
                        swanlab.log(log_dict, step=self.example_counter)
                    except Exception as e:
                        print(f"Warning: swanlab not initialized or log failed, skipping log. Error: {e}")
                ##############################################

                if self.example_counter > 0:
                    if self.config.debug:
                        rank0_print('skipping save in debug mode')
                    else:
                        # output_dir = os.path.join(self.run_dir, f'step-{self.example_counter}')
                        # output_dir = os.path.join(self.config.output_dir, f'step-{self.example_counter}')
                        # rank0_print(f'creating checkpoint to write to {output_dir}...')
                        # # customize the save path
                        # self.save(output_dir, mean_eval_metrics)
            #### END EVALUATION ####
            
                        #### Model Selection: Save the best model based on the evaluation metric
                        current_eval_metric = mean_eval_metrics[self.config.eval_metric]  # Use your desired eval metric
                        if best_eval_metric is None or current_eval_metric < best_eval_metric:
                            # If a better model is found, delete the previous best model
                            if best_model_path is not None and os.path.exists(best_model_path):
                                rank0_print(f'Removing previous best model at {best_model_path}')
                                if self.rank == 0:
                                    shutil.rmtree(best_model_path)


                            best_eval_metric = current_eval_metric
                            best_model_path = os.path.join(self.config.output_dir, f'step-{self.example_counter}')
                            rank0_print(f'New best model with {self.config.eval_metric}={best_eval_metric} at step {self.example_counter}, saving to {best_model_path}')
                            self.save(best_model_path, mean_eval_metrics)
                            patience_counter = 0  # Reset the patience counter
                        else:
                            patience_counter += 1
                            rank0_print(f'No improvement in {self.config.eval_metric} after {patience_counter} evals.')
                        
                        # Early Stopping: Stop training if no improvement after `patience` evaluations
                        if patience_counter >= self.config.patience:
                            rank0_print(f'Early stopping triggered after {patience_counter} evaluations without improvement.')
                            break
            
            #### BEGIN TRAINING ####
            self.policy.train()

            start_time = time.time()
            batch_metrics = defaultdict(list)
            for microbatch_idx in range(self.config.gradient_accumulation_steps):
                global_microbatch = slice_and_move_batch_for_device(batch, microbatch_idx, self.config.gradient_accumulation_steps, self.rank)
                local_microbatch = slice_and_move_batch_for_device(global_microbatch, self.rank, self.world_size, self.rank)
                loss, metrics = self.get_batch_metrics(local_microbatch, self.config.loss, train=True)
                (loss / self.config.gradient_accumulation_steps).backward()

                for k, v in metrics.items():
                    if not isinstance(v, list):
                        v = [v] 
                    batch_metrics[k].extend(v)

            grad_norm = self.clip_gradient()
            self.optimizer.step()
            self.scheduler.step()
            self.optimizer.zero_grad()

            step_time = time.time() - start_time
            examples_per_second = self.config.batch_size / step_time
            batch_metrics['examples_per_second'].append(examples_per_second)
            batch_metrics['grad_norm'].append(grad_norm)

            self.batch_counter += 1
            self.example_counter += self.config.batch_size

            if last_log is None or time.time() - last_log > self.config.minimum_log_interval_secs:
                mean_train_metrics = {k: sum(v) / len(v) for k, v in batch_metrics.items()}
                mean_train_metrics['counters/examples'] = self.example_counter
                mean_train_metrics['counters/updates'] = self.batch_counter
                rank0_print(f'train stats after {self.example_counter} examples: {formatted_dict(mean_train_metrics)}')

                # if self.config.wandb.enabled and self.rank == 0:
                #     wandb.log(mean_train_metrics, step=self.example_counter)

                last_log = time.time()
            else:
                rank0_print(f'skipping logging after {self.example_counter} examples to avoid logging too frequently')
            #### END TRAINING ####

    def clip_gradient(self):
        """Clip the gradient norm of the parameters of a non-FSDP policy."""
        return torch.nn.utils.clip_grad_norm_(self.policy.parameters(), self.config.max_grad_norm).item()

    def write_state_dict(self, step: int, state: Dict[str, torch.Tensor], metrics: Dict, filename: str, dir_name: Optional[str] = None):
        """Write a checkpoint to disk."""
        if dir_name is None:
            dir_name = os.path.join(self.run_dir, f'LATEST')

        os.makedirs(dir_name, exist_ok=True)
        output_path = os.path.join(dir_name, filename)
        rank0_print(f'writing checkpoint to {dir_name} and {output_path}...')
        torch.save({
            'step_idx': step,
            'state': state,
            'metrics': metrics if metrics is not None else {},
        }, output_path)
    
    def save(self, output_dir: Optional[str] = None, metrics: Optional[Dict] = None):
        """Save policy, optimizer, and scheduler state to disk."""

        policy_state_dict = self.policy.state_dict()
        self.write_state_dict(self.example_counter, policy_state_dict, metrics, 'policy.pt', output_dir)
        del policy_state_dict

        optimizer_state_dict = self.optimizer.state_dict()
        self.write_state_dict(self.example_counter, optimizer_state_dict, metrics, 'optimizer.pt', output_dir)
        del optimizer_state_dict

        scheduler_state_dict = self.scheduler.state_dict()
        self.write_state_dict(self.example_counter, scheduler_state_dict, metrics, 'scheduler.pt', output_dir)

class UnpairedPreferenceTrainer(BasicTrainer):
    use_reference_model = True

    """A trainer for any loss that doesn't use paired preference, like KTO."""
    def forward(self, model: nn.Module, batch: Dict[str, Union[List, torch.LongTensor]], use_cache: bool=False) -> Tuple[torch.FloatTensor, torch.FloatTensor, torch.FloatTensor, torch.BoolTensor]:
        """Run the given model on the given batch of inputs.
        
        Returns:
            chosen_logps: log probabilities of chosen examples 
            rejected_logps: log probabilities of rejected examples
            use_cache: if true, expecte to get cached logprobs from the model
        """
        with self.accelerator.autocast():
            if use_cache:
                all_logps = model(batch['target_combined_input_ids']).to(self.policy_dtype)
            else:
                all_logits = model(
                    batch['target_combined_input_ids'], 
                    attention_mask=batch['target_combined_attention_mask'],
                ).logits.to(self.policy_dtype)
            
                all_logps = self.get_batch_logps(all_logits, batch['target_labels'])

        assert all_logps.shape[0] == len(batch['status'])
        chosen_idx = [i for i in range(all_logps.shape[0]) if batch['status'][i] == 'chosen']
        rejected_idx = [i for i in range(all_logps.shape[0]) if batch['status'][i] == 'rejected']

        chosen_logps = all_logps[chosen_idx, ...]
        rejected_logps = all_logps[rejected_idx, ...]
        return chosen_logps, rejected_logps

    def get_batch_metrics(self, batch: Dict[str, Union[List, torch.LongTensor]], mode: str='train'):
        """Compute the loss and other metrics for the given batch of inputs."""
        metrics = {}

        if self.reference_model is None:
            policy_chosen_logps, policy_rejected_logps = self.forward(self.policy, batch)
            losses, chosen_rewards, rejected_rewards = self.loss(policy_chosen_logps, policy_rejected_logps)
        else:
            policy_chosen_logps, policy_rejected_logps = self.forward(self.policy, batch)
            with torch.no_grad():
                reference_chosen_logps, reference_rejected_logps = self.forward(self.reference_model, batch, use_cache=self.config.cache_reference_logprobs)
            losses, chosen_rewards, rejected_rewards = self.loss(policy_chosen_logps, policy_rejected_logps, reference_chosen_logps, reference_rejected_logps)

        # all_gather treats empty lists/tensors poorly, and empty lists can occur because a batch can contain all chosen or all rejected example
        # therefore, concatenate chosen + rejected rewards before all_gather
        combined_rewards = torch.cat((chosen_rewards.detach(), rejected_rewards.detach()), 0)
        combined_statuses = torch.Tensor([1] * len(chosen_rewards) + [0] * len(rejected_rewards))

        all_rewards = self.accelerator.gather(combined_rewards.detach())
        all_statuses = self.accelerator.gather(combined_statuses.detach())
        chosen_rewards_idx = [ i for i in range(len(all_statuses)) if all_statuses[i].item() == 1 ]
        rejected_rewards_idx = [ i for i in range(len(all_statuses)) if all_statuses[i].item() == 0 ]

        metrics[f'rewards_{mode}/chosen'] = all_rewards[chosen_rewards_idx]
        metrics[f'rewards_{mode}/rejected'] = all_rewards[rejected_rewards_idx]
        metrics[f'rewards_{mode}/margins'] = torch.Tensor([(all_rewards[chosen_rewards_idx].mean().nan_to_num(0) - all_rewards[rejected_rewards_idx].mean().nan_to_num(0)).item()])
        metrics[f'loss/{mode}'] = self.accelerator.gather(losses.mean().detach()).mean()

        del policy_chosen_logps, policy_rejected_logps
        del combined_rewards, combined_statuses, all_rewards, all_statuses, chosen_rewards_idx, rejected_rewards_idx, all_devices_losses

        if self.reference_model:
            del reference_chosen_logps, reference_rejected_logps

        return losses.sum(), metrics

class FSDPTrainer(BasicTrainer):
    def __init__(self, policy: nn.Module, config: DictConfig, seed: int, run_dir: str, reference_model: Optional[nn.Module] = None, rank: int = 0, world_size: int = 1):
        """A trainer subclass that uses PyTorch FSDP to shard the model across multiple GPUs.
        
           This trainer will shard both the policy and reference model across all available GPUs.
           Models are sharded at the block level, where the block class name is provided in the config.
        """

        super().__init__(policy, config, seed, run_dir, reference_model, rank, world_size)
        assert config.model.block_name is not None, 'must specify model.block_name (e.g., GPT2Block or GPTNeoXLayer) for FSDP'

        wrap_class = get_block_class_from_model(policy, config.model.block_name)
        model_auto_wrap_policy = functools.partial(transformer_auto_wrap_policy, transformer_layer_cls={wrap_class},)

        shared_fsdp_kwargs = dict(
            auto_wrap_policy=model_auto_wrap_policy,
            sharding_strategy=ShardingStrategy.FULL_SHARD,
            cpu_offload=CPUOffload(offload_params=False),
            backward_prefetch=BackwardPrefetch.BACKWARD_PRE,
            device_id=rank,
            ignored_modules=None,
            limit_all_gathers=False,
            use_orig_params=False,
            sync_module_states=False
        )

        rank0_print('Sharding policy...')
        mp_dtype = getattr(torch, config.model.fsdp_policy_mp) if config.model.fsdp_policy_mp is not None else None
        policy_mp_policy = MixedPrecision(param_dtype=mp_dtype, reduce_dtype=mp_dtype, buffer_dtype=mp_dtype)
        self.policy = FSDP(policy, **shared_fsdp_kwargs, mixed_precision=policy_mp_policy)

        if config.activation_checkpointing:
            rank0_print('Attempting to enable activation checkpointing...')
            try:
                # use activation checkpointing, according to:
                # https://pytorch.org/blog/scaling-multimodal-foundation-models-in-torchmultimodal-with-pytorch-distributed/
                #
                # first, verify we have FSDP activation support ready by importing:
                from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
                    checkpoint_wrapper,
                    apply_activation_checkpointing,
                    CheckpointImpl,
                )
                non_reentrant_wrapper = functools.partial(
                    checkpoint_wrapper,
                    offload_to_cpu=False,
                    checkpoint_impl=CheckpointImpl.NO_REENTRANT,
                )
            except Exception as e:
                rank0_print('FSDP activation checkpointing not available:', e)
            else:
                check_fn = lambda submodule: isinstance(submodule, wrap_class)
                rank0_print('Applying activation checkpointing wrapper to policy...')
                apply_activation_checkpointing(self.policy, checkpoint_wrapper_fn=non_reentrant_wrapper, check_fn=check_fn)
                rank0_print('FSDP activation checkpointing enabled!')

        if config.loss.name in {'dpo', 'ipo','gdpo', 'btdpo', 'cdpo','kto'}:
            rank0_print('Sharding reference model...')
            self.reference_model = FSDP(reference_model, **shared_fsdp_kwargs)
        
        print('Loaded model on rank', rank)
        dist.barrier()

    def clip_gradient(self):
        """Clip the gradient norm of the parameters of an FSDP policy, gathering the gradients across all GPUs."""
        return self.policy.clip_grad_norm_(self.config.max_grad_norm).item()
    
    def save(self, output_dir=None, metrics=None):
        """Save policy, optimizer, and scheduler state to disk, gathering from all processes and saving only on the rank 0 process."""
        save_policy = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
        with FSDP.state_dict_type(self.policy, StateDictType.FULL_STATE_DICT, state_dict_config=save_policy):
            policy_state_dict = self.policy.state_dict()

        if self.rank == 0:
            self.write_state_dict(self.example_counter, policy_state_dict, metrics, 'policy.pt', output_dir)
        del policy_state_dict
        dist.barrier()

        save_policy = FullOptimStateDictConfig(offload_to_cpu=True, rank0_only=True)
        with FSDP.state_dict_type(self.policy, StateDictType.FULL_STATE_DICT, optim_state_dict_config=save_policy):
            optimizer_state_dict = FSDP.optim_state_dict(self.policy, self.optimizer)

        if self.rank == 0:
            self.write_state_dict(self.example_counter, optimizer_state_dict, metrics, 'optimizer.pt', output_dir)
        del optimizer_state_dict
        dist.barrier()

        if self.rank == 0:
            scheduler_state_dict = self.scheduler.state_dict()
            self.write_state_dict(self.example_counter, scheduler_state_dict, metrics, 'scheduler.pt', output_dir)
        dist.barrier()
        
class TensorParallelTrainer(BasicTrainer):
    def __init__(self, policy, config, seed, run_dir, reference_model=None, rank=0, world_size=1):
        """A trainer subclass that uses TensorParallel to shard the model across multiple GPUs.

           Based on https://github.com/BlackSamorez/tensor_parallel. Note sampling is extremely slow,
              see https://github.com/BlackSamorez/tensor_parallel/issues/66.
        """
        super().__init__(policy, config, seed, run_dir, reference_model, rank, world_size)
        
        rank0_print('Sharding policy...')
        self.policy = tp.tensor_parallel(policy, sharded=True)
        if config.loss.name in {'dpo', 'ipo','gdpo', 'btdpo', 'cdpo','kto'}:
            rank0_print('Sharding reference model...')
            self.reference_model = tp.tensor_parallel(reference_model, sharded=False)

    def save(self, output_dir=None, metrics=None):
        """Save (unsharded) policy state to disk."""
        with tp.save_tensor_parallel(self.policy):
            policy_state_dict = self.policy.state_dict()
    
        self.write_state_dict(self.example_counter, policy_state_dict, metrics, 'policy.pt', output_dir)
        del policy_state_dict
        
class KTOTrainer(UnpairedPreferenceTrainer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def loss(self,
        policy_chosen_logps: torch.FloatTensor,
        policy_rejected_logps: torch.FloatTensor,
        policy_KL_logps: torch.FloatTensor,
        reference_chosen_logps: torch.FloatTensor,
        reference_rejected_logps: torch.FloatTensor,
        reference_KL_logps: torch.FloatTensor,
        *args,
        ) -> Tuple[torch.FloatTensor, torch.FloatTensor, torch.FloatTensor]:
        """Compute the Kahneman-Tversky loss for a batch of policy and reference model log probabilities.

        If generation y ~ p_desirable, we have the 'desirable' loss:
            L(x, y) := 1 - sigmoid(beta * ([log p_policy(y|x) - log p_reference(y|x)] - KL(p_policy || p_reference)))
        If generation y ~ p_undesirable, we have the 'undesirable' loss:
            L(x, y) := 1 - sigmoid(beta * (KL(p_policy || p_reference) - [log p_policy(y|x) - log p_reference(y|x)]))

        The desirable losses are weighed by config.loss.desirable_weight.
        The undesirable losses are weighed by config.loss.undesirable_weight.
        This should be used to address imbalances in the ratio of desirable:undesirable examples respectively.

        The KL term is estimated by matching x with unrelated outputs y', then calculating the average log ratio
        log p_policy(y'|x) - log p_reference(y'|x). Doing so avoids the requirement that there be equal numbers of 
        desirable and undesirable examples in the microbatch.
        """
        KL_rewards = policy_KL_logps.sum(-1) - reference_KL_logps.sum(-1)
        # take mean of the KL estimates across all devices in this step
        KL = self.accelerator.gather(KL_rewards.detach()).mean().clamp(min=0)

        if policy_chosen_logps.shape[0] != 0:
            chosen_rewards = (policy_chosen_logps.sum(-1) - reference_chosen_logps.sum(-1))
            chosen_losses = self.config.loss.desirable_weight * (1 - F.sigmoid(self.config.loss.beta * (chosen_rewards - KL)))
        else:
            # important to cast to policy_dtype; otherwise error will occur during all_gather
            chosen_losses = torch.Tensor([]).to(self.policy_dtype)
            chosen_rewards = torch.Tensor([]).to(self.policy_dtype)
        
        if policy_rejected_logps.shape[0] != 0:
            rejected_rewards = (policy_rejected_logps.sum(-1) - reference_rejected_logps.sum(-1))
            rejected_losses = self.config.loss.undesirable_weight * (1 - F.sigmoid(self.config.loss.beta * (KL - rejected_rewards)))
        else:
            # important to cast to policy_dtype; otherwise error will occur during all_gather
            rejected_losses = torch.Tensor([]).to(self.policy_dtype)
            rejected_rewards = torch.Tensor([]).to(self.policy_dtype)
        print("devices of losses", chosen_losses.device, rejected_losses.device)
        losses = torch.cat((chosen_losses, rejected_losses), 0)

        return losses, chosen_rewards.detach(), rejected_rewards.detach(), KL.detach()
    
    def forward(self, model: nn.Module, batch: Dict[str, Union[List, torch.LongTensor]], use_cache: bool=False) -> Tuple[torch.FloatTensor, torch.FloatTensor, torch.FloatTensor]:
        """Run the given model on the given batch of inputs.
        
        Args:
            - model: the model to use for the forward pass
            - batch: the microbatch (should have the input ids, attention mask, and labels)
            - use_cache: if true, can get cached logprobs instead

        Returns:
            chosen_logps: log probabilities of chosen examples
            rejected_logps: log probabilities of rejected examples
            KL_logps: log probabilities of the unmatched y'|x (used to estimate the KL divergence between policy and reference)
        """
        batch = exclude_belief_from_batch(batch, self.tokenizer)
        with self.accelerator.autocast():
            with torch.no_grad():
                if use_cache:
                    KL_logps = model(batch[f'KL_combined_input_ids']).to(self.policy_dtype)
                else:
                    KL_logits = model(
                        batch[f'KL_combined_input_ids'],
                        attention_mask=batch[f'KL_combined_attention_mask']
                    ).logits.to(self.policy_dtype)

                    KL_logps = self.get_batch_logps(KL_logits, batch[f'KL_labels'])

            if use_cache:
                target_logps = model(batch[f'target_combined_input_ids']).to(self.policy_dtype)
            else:
                target_logits = model(
                    batch[f'target_combined_input_ids'],
                    attention_mask=batch[f'target_combined_attention_mask']
                ).logits.to(self.policy_dtype)

                target_logps = self.get_batch_logps(target_logits, batch[f'target_labels'])

        assert target_logps.shape[0] == len(batch['status'])
        chosen_idx = [i for i in range(target_logps.shape[0]) if batch['status'][i] == 'chosen']
        rejected_idx = [i for i in range(target_logps.shape[0]) if batch['status'][i] == 'rejected']
        chosen_logps = target_logps[chosen_idx, ...]
        rejected_logps = target_logps[rejected_idx, ...]

        return chosen_logps, rejected_logps, KL_logps
    
    # GDPO version
    def get_batch_metrics(self, batch: Dict[str, Union[List, torch.LongTensor]], mode: str='train'):
        """Compute the loss and other metrics for the given batch of inputs."""
        metrics = {}
        policy_chosen_logits = self.policy(
                batch['target_combined_input_ids'], 
                attention_mask=batch['target_combined_attention_mask'],
            ).logits.to(self.policy_dtype)
        CE_losses, JS_divergence, cls_sum = _CE_loss(batch, policy_chosen_logits, self.tokenizer)
        policy_logps_belief = _get_batch_logps_belief(batch, policy_chosen_logits, batch['target_labels'], self.tokenizer, average_log_prob=True)
        # policy_logps_belief = self.get_batch_logps(batch, policy_chosen_logits, batch['target_labels'])

        policy_chosen_logps, policy_rejected_logps, policy_KL_logps = self.forward(self.policy, batch)
        with torch.no_grad():
            reference_chosen_logps, reference_rejected_logps, reference_KL_logps = self.forward(self.reference_model, batch, use_cache=self.config.cache_reference_logprobs)

        
        losses, chosen_rewards, rejected_rewards, KL = self.loss(
            policy_chosen_logps,
            policy_rejected_logps,
            policy_KL_logps,
            reference_chosen_logps,
            reference_rejected_logps,
            reference_KL_logps,
        )

        combined_rewards = torch.cat((chosen_rewards.detach(), rejected_rewards.detach()), 0)
        combined_statuses = torch.Tensor([1] * len(chosen_rewards) + [0] * len(rejected_rewards))

        all_rewards = self.accelerator.gather(combined_rewards)
        all_statuses = self.accelerator.gather(combined_statuses)
        all_KL = self.accelerator.gather(KL)
        chosen_rewards_idx = [ i for i in range(len(all_statuses)) if all_statuses[i].item() == 1 ]
        rejected_rewards_idx = [ i for i in range(len(all_statuses)) if all_statuses[i].item() == 0 ]

        metrics[f'rewards_{mode}/chosen'] = all_rewards[chosen_rewards_idx]
        metrics[f'rewards_{mode}/rejected'] = all_rewards[rejected_rewards_idx]
        metrics[f'rewards_{mode}/margins'] = torch.Tensor([(all_rewards[chosen_rewards_idx].mean().nan_to_num(0) - all_rewards[rejected_rewards_idx].mean().nan_to_num(0)).item()])
        metrics[f'rewards_{mode}/KL_estimate'] = all_KL

        losses = CE_losses - policy_logps_belief

        metrics[f'loss/{mode}'] = self.accelerator.gather(losses.mean().detach()).mean()
        metrics[f'CE_losses/{mode}'] = self.accelerator.gather(CE_losses.mean().detach()).mean()
        metrics[f'JS_divergence/{mode}'] = self.accelerator.gather(JS_divergence.mean().detach()).mean()
        metrics[f'cls_sum/{mode}'] = self.accelerator.gather(cls_sum.mean().detach()).mean()
        metrics[f'policy_logps_belief/{mode}'] = self.accelerator.gather(policy_logps_belief.mean().detach()).mean()

        del policy_chosen_logps, policy_rejected_logps, policy_KL_logps, reference_chosen_logps, reference_rejected_logps, reference_KL_logps
        del combined_rewards, combined_statuses, all_rewards, all_statuses, chosen_rewards_idx, rejected_rewards_idx, all_KL

        return losses.sum(), metrics
    
