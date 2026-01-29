import os
big_space_dir = "/data1/public/rhye/tmp_all"
os.makedirs(big_space_dir, exist_ok=True)
os.environ["TMPDIR"] = big_space_dir
os.environ["WANDB_CACHE_DIR"] = big_space_dir
os.environ["WANDB_DIR"] = big_space_dir
os.environ["XDG_CACHE_HOME"] = os.path.join(big_space_dir, "cache")
os.environ["TORCH_HOME"] = os.path.join(big_space_dir, "torch")
import shutil
import subprocess
import multiprocessing
from omegaconf import OmegaConf
import numpy as np
from astropy.io import fits
import glob
from tqdm import tqdm
from data_pre.skirt import *
import time
import random
BASE_CONFIG_DIR = "Anonymize/code/astre_train/configs/generation"
LOG_ROOT = "Anonymize/code/astre_train/logs/lr=1e-4_4"
PYTHON_PATH = "/data/public/renhaoye/miniforge-pypy3/envs/ai4galaxy/bin/python"
DATASET_OUTPUT_ROOT = "Anonymize/dataset/"
MAX_WORKERS = 2
def get_unique_params(param_list):
    unique_configs = []
    seen = set()
    for p in param_list:
        fingerprint = frozenset(p.items())
        if fingerprint not in seen:
            seen.add(fingerprint)
            unique_configs.append(p)
    return unique_configs
BASE_PARAMS = {
    "read_noise": 3,
    "rotate_num": 1,
    "pixel_scale": 0.1,
    "crop_size": 64,
    "downsample_factor": 3,
    "seeing": 1.0,
    "seeing_std": 0.3,
    "zp": 24.6,
    "exposure_time": 100,
    "n_frames": 3,
    "mu_sky": 25
}

RAW_PARAM_GROUPS = []
for sky in [22, 28]:
    p = BASE_PARAMS.copy()
    p.update({"mu_sky": sky})
    RAW_PARAM_GROUPS.append(p)
# for sky in [24, 25]:
#     p = BASE_PARAMS.copy()
#     p.update({"mu_sky": sky})
#     RAW_PARAM_GROUPS.append(p)

# for nf in [1]:
#     p = BASE_PARAMS.copy()
#     p.update({"n_frames": nf})
#     RAW_PARAM_GROUPS.append(p)

for et in [60]:
    p = BASE_PARAMS.copy()
    p.update({"exposure_time": et})
    RAW_PARAM_GROUPS.append(p)
    
# for et in [2, 6]:
#     p = BASE_PARAMS.copy()
#     p.update({"read_noise": et})
#     RAW_PARAM_GROUPS.append(p)
PARAM_GROUPS = get_unique_params(RAW_PARAM_GROUPS)
TARGET_GPU_ID = "0"
def get_original_dir_name(params):
    mu_sky = params.get("mu_sky", 23)
    read_noise = params.get("read_noise", 3)
    n_frames = params.get("n_frames", 2)
    rotate_num = params.get("rotate_num", 1)
    exposure_time = params.get("exposure_time", 1)
    return f"skirt_sky{mu_sky}_rn{read_noise}_n{n_frames}_ept{exposure_time}"
def run_individual_task(args):
    """
    args: (config_path, base_exp_name, pool_idx, config_suffix)
    """
    config_path, base_exp_name, pool_idx, config_suffix = args
    dataset_log_root = os.path.join(LOG_ROOT, base_exp_name) 
    os.makedirs(dataset_log_root, exist_ok=True)
    
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = TARGET_GPU_ID
    wait_time = (pool_idx % MAX_WORKERS) * 20 + random.uniform(0, 5)
    time.sleep(wait_time)
    
    try:
        train_cmd = [
            PYTHON_PATH, "main.py", "-t", "True",
            "--base", config_path, 
            "--name", config_suffix, 
            "--logdir", dataset_log_root,
            "--gpus", "0," 
        ]
        subprocess.run(train_cmd, check=True, env=env)
        search_pattern = os.path.join(dataset_log_root, f"202*_{config_suffix}") 
        timestamp_dirs = sorted(glob.glob(search_pattern))
        
        if not timestamp_dirs:
            all_dirs = [os.path.join(dataset_log_root, d) for d in os.listdir(dataset_log_root)]
            timestamp_dirs = sorted(
                [d for d in all_dirs if os.path.isdir(d) and d.endswith(config_suffix)],
                key=os.path.getmtime
            )

        if not timestamp_dirs:
            return

        latest_run_dir = timestamp_dirs[-1] 
        rec_cmd = [
            PYTHON_PATH, "rec.py",
            "--logdirs", latest_run_dir,
            "--device", "cuda:0"
        ]
        subprocess.run(rec_cmd, check=True, env=env)
        
    except Exception as e:
        print(f"!!! {base_exp_name} ({config_suffix}): {e}")

def process_experiment_group(params):
    dir_name = get_original_dir_name(params)
    dataset_root = os.path.join(DATASET_OUTPUT_ROOT, dir_name)
    success_flag = os.path.join(dataset_root, ".success")

    if os.path.exists(success_flag):
        print(f">>> ")
    else:
        generator = DatasetGenerator(**params)
        generator.generate(num_processes=32)
        os.makedirs(dataset_root, exist_ok=True)
        with open(success_flag, "w") as f: f.write("done")

    exp_name = dir_name
    new_config_dir = os.path.join(BASE_CONFIG_DIR, exp_name)
    os.makedirs(new_config_dir, exist_ok=True)
    
    config_basenames = [
        # "skirt_mse_s.yaml",
        "skirt_chi2.yaml", "skirt_mae_s.yaml",
                        ]
    task_list = []
    
    for i, fname in enumerate(config_basenames):
        src_path = os.path.join(BASE_CONFIG_DIR, fname)
        if not os.path.exists(src_path): continue
        
        config_suffix = fname.replace("skirt_", "").replace(".yaml", "")
        
        cfg = OmegaConf.load(src_path)
        cfg.data.params.train.dataset.path = [os.path.join(dataset_root, "train")]
        cfg.data.params.validation.dataset.path = [os.path.join(dataset_root, "valid")]
        if 'lightning' in cfg and 'trainer' in cfg.lightning:
             cfg.lightning.trainer.devices = "0,"
        
        dest_path = os.path.join(new_config_dir, fname)
        OmegaConf.save(cfg, dest_path)
        task_list.append((dest_path, exp_name, config_suffix))
        
    return task_list

if __name__ == "__main__":
    all_tasks_raw = []
    for params in PARAM_GROUPS:
        tasks = process_experiment_group(params)
        all_tasks_raw.extend(tasks)

    pool_tasks = [
        (t[0], t[1], i, t[2]) 
        for i, t in enumerate(all_tasks_raw)
    ]
    
    with multiprocessing.Pool(processes=MAX_WORKERS) as pool:
        pool.map(run_individual_task, pool_tasks)