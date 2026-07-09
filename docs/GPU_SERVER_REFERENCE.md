# GPU Server Reference

This file describes the cloud GPU server environment used for experiments. It is intended as project context for AI coding agents and experiment scripts.

## Connection

SSH command:

```bash
ssh gpu
```

## System Overview

- Hostname: `cpod-1sm5dl6kj3v9`
- OS: Ubuntu 22.04.5 LTS, Jammy Jellyfish
- Kernel: Linux `6.12.35-061235-generic`
- Architecture: `x86_64`
- Environment type: likely containerized cloud GPU environment
- Init system: not systemd, so `hostnamectl` and other systemd commands may not work

## CPU

- CPU model: AMD EPYC 7542 32-Core Processor
- Host topology shown by `lscpu`: 2 sockets, 32 cores per socket, 2 threads per core
- Total CPU threads reported: 128
- Online CPU threads available in this environment: `0-55`, likely 56 usable CPU threads
- NUMA nodes reported: 8

For CPU-heavy preprocessing or dataloaders, start conservatively and tune upward. For example, use 8-16 workers first, then increase if the workload benefits.

## Memory

- RAM: about 192 GiB
- Swap: 0 B

Because there is no swap, memory spikes can kill processes directly. For training jobs, keep an eye on host RAM as well as GPU memory.

Check memory:

```bash
free -h
```

## GPU

The server has 4 NVIDIA GeForce RTX 4090 GPUs.

| GPU | Model | VRAM |
| --- | --- | --- |
| 0 | NVIDIA GeForce RTX 4090 | 24564 MiB |
| 1 | NVIDIA GeForce RTX 4090 | 24564 MiB |
| 2 | NVIDIA GeForce RTX 4090 | 24564 MiB |
| 3 | NVIDIA GeForce RTX 4090 | 24564 MiB |

Approximate total VRAM: 96 GiB.

Driver and CUDA runtime from `nvidia-smi`:

- NVIDIA driver: `570.169`
- CUDA version reported by driver: `12.8`

CUDA compiler:

- `nvcc`: `/usr/local/cuda/bin/nvcc`
- CUDA compilation tools: `12.8`, `V12.8.61`

Useful GPU checks:

```bash
nvidia-smi
nvidia-smi -L
watch -n 1 nvidia-smi
```

Detailed GPU query:

```bash
nvidia-smi --query-gpu=name,index,uuid,memory.total,memory.used,memory.free,driver_version,temperature.gpu,power.draw,power.limit,utilization.gpu,utilization.memory --format=csv
```

## Disk Layout

Important filesystems:

| Mount | Size | Notes |
| --- | ---: | --- |
| `/` | 50G | Container root filesystem. Do not store large datasets/checkpoints here. |
| `/model` | 50T | Large shared/model storage. Use this for models, datasets, checkpoints, and experiment outputs. |
| `/dev/shm` | 96G | Shared memory. Useful for dataloaders and multiprocessing. |

Recommended workspace root:

```bash
mkdir -p /model/workspace
cd /model/workspace
```

Recommended project layout:

```text
/model/workspace/<project-name>/
  data/
  models/
  checkpoints/
  outputs/
  logs/
  scripts/
```

Avoid storing large files under:

```text
/root
/
/tmp
```

Check disk usage:

```bash
df -h
du -sh /model/* 2>/dev/null | sort -h
```

## Python And Conda

Miniconda is installed at:

```text
/usr/local/miniconda3
```

Current default experiment environment:

```text
py312
```

Python in `py312`:

```text
/usr/local/miniconda3/envs/py312/bin/python
Python 3.12.11
```

Activate environment:

```bash
conda activate py312
```

Check active environment:

```bash
echo $CONDA_DEFAULT_ENV
which python
python -V
```

Conda version:

```text
25.7.0
```

Configured conda channels include Tsinghua mirrors and default Anaconda channels.

## PyTorch CUDA Check

Run this before starting a training or inference job:

```bash
python - <<'PY'
import torch

print("torch:", torch.__version__)
print("cuda available:", torch.cuda.is_available())
print("torch cuda:", torch.version.cuda)
print("gpu count:", torch.cuda.device_count())

for i in range(torch.cuda.device_count()):
    props = torch.cuda.get_device_properties(i)
    print(i, torch.cuda.get_device_name(i), round(props.total_memory / 1024**3, 2), "GiB")
PY
```

Expected GPU count:

```text
4
```

## Multi-GPU Usage

To select specific GPUs:

```bash
CUDA_VISIBLE_DEVICES=0 python train.py
CUDA_VISIBLE_DEVICES=0,1 python train.py
CUDA_VISIBLE_DEVICES=0,1,2,3 python train.py
```

For PyTorch distributed training, a typical single-node 4-GPU launch is:

```bash
torchrun --standalone --nproc_per_node=4 train.py
```

If the code supports it, prefer explicit output and cache directories under `/model`.

Example:

```bash
export HF_HOME=/model/cache/huggingface
export TRANSFORMERS_CACHE=/model/cache/huggingface/transformers
export HF_DATASETS_CACHE=/model/cache/huggingface/datasets
export TORCH_HOME=/model/cache/torch
mkdir -p "$HF_HOME" "$TRANSFORMERS_CACHE" "$HF_DATASETS_CACHE" "$TORCH_HOME"
```

## Recommended Runtime Habits

Before running an experiment:

```bash
conda activate py312
nvidia-smi
df -h
free -h
```

During long jobs:

```bash
watch -n 1 nvidia-smi
```

Check running Python processes:

```bash
ps aux | grep python
```

Check GPU processes:

```bash
nvidia-smi pmon -c 1
```

## Shell Notes

The login shell may be zsh. If the prompt shows `(base)` instead of `(py312)`, activate the experiment environment:

```bash
conda activate py312
```

To auto-enter `py312` on zsh login, add this after the conda initialization block in `~/.zshrc`:

```zsh
conda activate py312
```

To stop conda from auto-activating `base`:

```bash
conda config --set auto_activate_base false
```

## Systemd Limitation

This environment is not booted with systemd as PID 1. Commands such as the following may fail:

```bash
hostnamectl
systemctl
service
```

Expected error:

```text
System has not been booted with systemd as init system (PID 1). Can't operate.
Failed to connect to bus: Host is down
```

Use process-level or shell-level configuration when possible.

## Quick Health Check

Use this command block to summarize the current server state:

```bash
echo "===== SYSTEM ====="
hostname
uname -a
cat /etc/os-release

echo "===== CPU ====="
lscpu | head -n 30

echo "===== MEMORY ====="
free -h

echo "===== DISK ====="
df -h

echo "===== GPU ====="
nvidia-smi
nvidia-smi -L

echo "===== CUDA ====="
which nvcc
nvcc --version 2>/dev/null || echo "nvcc not found"

echo "===== PYTHON ====="
which python
python -V
python -c "import sys; print(sys.executable); print(sys.version)"

echo "===== CONDA ====="
conda info 2>/dev/null || echo "conda not found"
conda env list 2>/dev/null || true
```

## AI Agent Guidance

When using this server for experiments:

- Assume the intended Python environment is `py312`.
- Assume 4 RTX 4090 GPUs are available unless `nvidia-smi` shows active jobs.
- Put large files, datasets, model weights, caches, checkpoints, and logs under `/model`, not under `/`.
- Keep root filesystem usage low because `/` is only about 50G.
- Prefer `/model/workspace/<project-name>` as the working directory for experiments.
- Verify PyTorch CUDA availability before debugging model code.
- Do not rely on systemd commands.
- Be careful with memory spikes because there is no swap.
- For multi-GPU jobs, use `CUDA_VISIBLE_DEVICES` or `torchrun` explicitly.

