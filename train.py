import torch
torch.backends.cuda.matmul.allow_tf32 = True
import torch.nn as nn
import transformers
from utils import get_local_dir, get_local_run_dir, disable_dropout, init_distributed, get_open_port
import os
import hydra
import torch.multiprocessing as mp
from omegaconf import OmegaConf, DictConfig
import trainers
import swanlab  # <--- 1. 导入 swanlab
import json
import socket
from typing import Optional, Set
import resource

OmegaConf.register_new_resolver("get_local_run_dir", lambda exp_name, local_dirs: get_local_run_dir(exp_name, local_dirs))

def worker_main(rank: int, world_size: int, config: DictConfig, policy: nn.Module, reference_model: Optional[nn.Module] = None):
    """Main function for each worker process (may be only 1 for BasicTrainer/TensorParallelTrainer)."""
    if 'FSDP' in config.trainer:
        init_distributed(rank, world_size, port=config.fsdp_port)
    
    # <--- 2. 修改调试模式下的屏蔽逻辑
    if config.debug:
        # 屏蔽 swanlab 的输出
        swanlab.init = lambda *args, **kwargs: None
        swanlab.log = lambda *args, **kwargs: None

    # <--- 3. 修改 Rank 0 的初始化逻辑
    if rank == 0:
        # 注意：这里不再检查 config.wandb.enabled，除非你想保留这个开关控制 swanlab
        # 建议直接使用 swanlab 的配置
        if not config.debug:
            # 设置 SwanLab 的缓存/存储目录
            os.environ['SWANLAB_CACHE_DIR'] = get_local_dir(config.local_dirs)
            
            swanlab.init(
                project=config.swanlab.project, 
                config=OmegaConf.to_container(config),
                logdir=get_local_dir(config.local_dirs), 
                experiment_name=config.exp_name, 
                username=config.swanlab.entity,
                # mode='offline', 
            )

    TrainerClass = getattr(trainers, config.trainer)
    print(f'Creating trainer on process {rank} with world size {world_size}')
    trainer = TrainerClass(policy, config, config.seed, config.local_run_dir, reference_model=reference_model, rank=rank, world_size=world_size)

    trainer.train()
    trainer.save()


@hydra.main(version_base=None, config_path="config", config_name="config")
def main(config: DictConfig):
    """Main entry point for training. Validates config, creates/initializes model(s), and kicks off worker process(es)."""

    # Resolve hydra references, e.g. so we don't re-compute the run directory
    OmegaConf.resolve(config)

    missing_keys: Set[str] = OmegaConf.missing_keys(config)
    if missing_keys:
        raise ValueError(f"Got missing keys in config:\n{missing_keys}")

    if config.eval_every % config.batch_size != 0:
        print('WARNING: eval_every must be divisible by batch_size')
        print('Setting eval_every to', config.eval_every - config.eval_every % config.batch_size)
        config.eval_every = config.eval_every - config.eval_every % config.batch_size

    if 'FSDP' in config.trainer and config.fsdp_port is None:
        free_port = get_open_port()
        print('no FSDP port specified; using open port for FSDP:', free_port)
        config.fsdp_port = free_port

    print(OmegaConf.to_yaml(config))

    config_path = os.path.join(config.local_run_dir, 'config.yaml')
    with open(config_path, 'w') as f:
        OmegaConf.save(config, f)

    print('=' * 80)
    print(f'Writing to {socket.gethostname()}:{config.local_run_dir}')
    print('=' * 80)
 
    os.environ['XDG_CACHE_HOME'] = get_local_dir(config.local_dirs)
    print('building policy')
    model_kwargs = {'device_map': 'balanced'} if config.trainer == 'BasicTrainer' else {}
    policy_dtype = getattr(torch, config.model.policy_dtype)
    policy = transformers.AutoModelForCausalLM.from_pretrained(
        config.model.name_or_path, cache_dir=get_local_dir(config.local_dirs), low_cpu_mem_usage=True, torch_dtype=policy_dtype, **model_kwargs)
    disable_dropout(policy)
    

    if config.loss.name in {'dpo', 'ipo', 'gdpo', 'btdpo', 'cdpo', 'kto'}:
        print('building reference model', config.loss.name)
        reference_model_dtype = getattr(torch, config.model.reference_dtype)
        reference_model = transformers.AutoModelForCausalLM.from_pretrained(
            config.model.name_or_path, cache_dir=get_local_dir(config.local_dirs), low_cpu_mem_usage=True, torch_dtype=reference_model_dtype, **model_kwargs)
        disable_dropout(reference_model)
        print('reference model device:', reference_model.device)
    else:
        reference_model = None
    

    if config.model.archive is not None:
        state_dict = torch.load(config.model.archive, map_location='cpu')
        step, metrics = state_dict['step_idx'], state_dict['metrics']
        print(f'loading pre-trained weights at step {step} from {config.model.archive} with metrics {json.dumps(metrics, indent=2)}')
        
        # --- 修改开始：增加过滤逻辑 ---
        # 1. 提取原始 state dict
        original_state = state_dict['state']
        
        # 2. 过滤掉 GPT-2 特有的缓冲区键 (attn.bias, masked_bias)
        # 这些键是运行时动态生成的，不应包含在加载的权重中
        filtered_state = {}
        for k, v in original_state.items():
            if ".attn.bias" not in k and ".attn.masked_bias" not in k:
                filtered_state[k] = v
        
        print(f"Filtered {len(original_state) - len(filtered_state)} buffer keys (e.g., attn.bias).")

        # 3. 加载过滤后的权重，使用 strict=False 防止报错
        policy.load_state_dict(filtered_state, strict=False)
        
        if config.loss.name in {'dpo', 'ipo', 'gdpo', 'btdpo', 'cdpo', 'kto'}:
            reference_model.load_state_dict(filtered_state, strict=False)
            print('reference model device:', reference_model.device)
        # --- 修改结束 ---

        # policy.load_state_dict(state_dict['state'])  # 原代码已注释
        # if config.loss.name in {'dpo', 'ipo', 'gdpo', 'cdpo', 'kto'}:
        #     reference_model.load_state_dict(state_dict['state']) # 原代码已注释
        #     print('reference model device:', reference_model.device)
        
        print('loaded pre-trained weights')
    
    if 'FSDP' in config.trainer:
        world_size = torch.cuda.device_count()
        print('starting', world_size, 'processes for FSDP training')
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        resource.setrlimit(resource.RLIMIT_NOFILE, (hard, hard))
        print(f'setting RLIMIT_NOFILE soft limit to {hard} from {soft}')
        mp.spawn(worker_main, nprocs=world_size, args=(world_size, config, policy, reference_model), join=True)
    else:
        print('starting single-process worker')
        worker_main(0, 1, config, policy, reference_model)


if __name__ == '__main__':
    main()