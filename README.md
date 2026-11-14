# vLLM Inference Demo with SmolLM2

This project compares **normal Hugging Face transformers inference** with **vLLM** using a small model, **SmolLM2-360M-Instruct**, so it runs on a laptop with only 4 GB of GPU memory.

## Files

| File | What it does |
|---|---|
| `pretrained_model.py` | Downloads the model from Hugging Face into `models/` |
| `normal_inference.py` | Runs the model with normal transformers and prints speed details |
| `Vllm_inference.py` | Runs the same model with vLLM and prints speed details |
| `pyproject.toml` | Project settings and Python dependencies (managed with `uv`) |
| `uv.lock` | Locked dependency versions |

## What you need

- Windows with **WSL2 (Ubuntu)** (vLLM works only on Linux)
- An NVIDIA GPU (4 GB VRAM is enough) with the latest Windows driver
- Python 3.12
- [uv](https://docs.astral.sh/uv/) package manager
- About 10 GB of free disk space

**Important:** `normal_inference.py` and `pretrained_model.py` run on Windows. `Vllm_inference.py` must run inside WSL Ubuntu.

---

## Step 1: Run the normal scripts on Windows

Open a terminal in the project folder:

```cmd
cd C:\Tasks\VLLM_PROJECT
uv sync
uv run python pretrained_model.py
uv run python normal_inference.py
```

> Do not add `vllm` to this project with `uv add vllm`. It does not work on native Windows, and the project name must not be `vllm` (it is named `vllm-project`).

If you get `operator torchvision::nms does not exist`, the `torch` and `torchvision` versions do not match. Fix it with:

```cmd
uv pip uninstall torch torchvision torchaudio
uv pip install torch torchvision torchaudio
```

## Step 2: Install Ubuntu in WSL

Open CMD **as Administrator**:

```cmd
wsl --install -d Ubuntu
```

Restart if asked, then create a username and password on first launch. Check installed distros and open Ubuntu:

```cmd
wsl -l -v
wsl -d Ubuntu
```

Check that WSL can see your GPU:

```bash
nvidia-smi
```

You do not need to install an NVIDIA driver inside Ubuntu. The Windows driver is shared.

## Step 3: Install vLLM inside Ubuntu

```bash
sudo apt update
sudo apt install -y build-essential python3-dev curl

# install uv
curl -LsSf https://astral.sh/uv/install.sh | sh
source ~/.local/bin/env

# create a Linux venv and install vLLM
uv venv --python 3.12 --seed ~/venvs/vllm-demo
source ~/venvs/vllm-demo/bin/activate
uv pip install vllm --torch-backend=auto
```

**Why is the venv in `~/venvs` and not in the project folder?**
Windows files appear in Linux under `/mnt/c/...` and reading from there is slow. The Windows `.venv` (with `Scripts\`) also cannot be used in Linux. vLLM is about 5 GB, so its venv stays on the Linux side.

## Step 4: Run the vLLM script

```bash
source ~/venvs/vllm-demo/bin/activate
cd /mnt/c/Tasks/VLLM_PROJECT
python Vllm_inference.py
```

Linux file names are case-sensitive, so use `Vllm_inference.py` exactly. Use Linux-style model paths in the script:

```python
model_folder = "/mnt/c/Tasks/VLLM_PROJECT/models/<model_folder>"
```

### Recommended settings for a 4 GB GPU

```python
llm = LLM(
    model=model_folder,
    gpu_memory_utilization=0.7,
    max_model_len=2048,
    enforce_eager=True,
)
```

---

## Sample results

| | Normal transformers (CPU) | vLLM (GPU) |
|---|---|---|
| Model load time | 5.69 sec | 28.58 sec |
| Single request speed | 8.63 tokens/sec | **19.69 tokens/sec** |
| Single request time | 5.68 sec | **2.49 sec** |
| Multi load | 10 requests in 45.14 sec | **100 requests in 3.75 sec** |
| Multi load throughput | 9.31 tokens/sec | **1,337.51 tokens/sec** |

The normal transformers run used the CPU (`Device: cpu`). Running it on the GPU would give a closer single-request comparison, but vLLM's advantage with many requests at once stays large.

## Why is vLLM so fast?

- **PagedAttention:** vLLM stores the model's memory (KV cache) in small pages, like an operating system does with RAM. Less GPU memory is wasted, so more requests fit at once.
- **Continuous batching:** Normal transformers answers requests one by one. vLLM groups many requests into one batch and keeps adding new ones as old ones finish, so the GPU stays busy.
- **CUDA graphs and compiled kernels:** At startup vLLM prepares optimized GPU code. Loading takes longer, but every request after that is faster.

## Common problems

| Problem | Fix |
|---|---|
| `operator torchvision::nms does not exist` | `torch` and `torchvision` versions mismatch. Reinstall them together (see Step 1) |
| `uv add vllm` says the project name matches the dependency | Rename the project in `pyproject.toml` (for example `vllm-project`) |
| `There is no distribution with the supplied name` | Run `wsl -l -v` and use the exact distro name |
| `ERROR_ALREADY_EXISTS` on `wsl --install` | Ubuntu is already installed. Open it with `wsl -d Ubuntu` |
| `.venv\Scripts\activate: command not found` in Ubuntu | The Windows venv does not work in Linux. Use `~/venvs/vllm-demo` |
| `uv: command not found` in Ubuntu | Use the installer in Step 3, or `sudo snap install astral-uv --classic` |
| `Free memory on device ... is less than desired GPU memory utilization` | Lower `gpu_memory_utilization` (for example `0.7`) and close other GPU apps |
| `Failed to find C compiler` | `sudo apt install -y build-essential python3-dev` |
| CUDA out of memory | Lower `max_model_len` (for example `1024`) or `gpu_memory_utilization` |
| `nvidia-smi` not found in WSL | Update your NVIDIA driver on Windows |