# Conditional Denoising Diffusion Probabilistic Model (DDPM) for Astronomical Image Denoising

### Made With NEO Agent

## Table of Contents
1. [Mathematical Theory](#mathematical-theory)
2. [Architecture Overview](#architecture-overview)
3. [Hardware Requirements](#hardware-requirements)
4. [Installation](#installation)
5. [Training Commands](#training-commands)
6. [Inference](#inference)
7. [Troubleshooting](#troubleshooting)

---

## Mathematical Theory

### 1. Forward Diffusion Process

The forward diffusion process gradually adds Gaussian noise to the data over $T$ timesteps according to a variance schedule $\{\beta_t\}_{t=1}^T$.

Given a data sample $x_0 \sim q(x_0)$, the forward process is defined as:

$$q(x_t | x_{t-1}) = \mathcal{N}(x_t; \sqrt{1-\beta_t} x_{t-1}, \beta_t \mathbf{I})$$

Through the reparameterization trick, we can sample $x_t$ directly from $x_0$:

$$x_t = \sqrt{\bar{\alpha}_t} x_0 + \sqrt{1-\bar{\alpha}_t} \epsilon, \quad \text{where } \epsilon \sim \mathcal{N}(0, \mathbf{I})$$

Where:
- $\alpha_t = 1 - \beta_t$
- $\bar{\alpha}_t = \prod_{s=1}^{t} \alpha_s$ (cumulative product)

### 2. Variance Schedules

Two common variance schedules are supported:

**Linear Schedule:**
$$\beta_t = \beta_{\text{min}} + t \cdot \frac{\beta_{\text{max}} - \beta_{\text{min}}}{T-1}$$

**Cosine Schedule (improved):**
$$\bar{\alpha}_t = \frac{f(t)}{f(0)}, \quad \text{where } f(t) = \cos\left(\frac{t/T + s}{1+s} \cdot \frac{\pi}{2}\right)^2$$

### 3. Reverse Denoising Process

The reverse process learns to denoise by approximating:

$$p_\theta(x_{t-1} | x_t) = \mathcal{N}(x_{t-1}; \mu_\theta(x_t, t), \Sigma_\theta(x_t, t))$$

The neural network $\epsilon_\theta$ predicts the noise $\epsilon$ that was added:

$$\mu_\theta(x_t, t) = \frac{1}{\sqrt{\alpha_t}}\left(x_t - \frac{\beta_t}{\sqrt{1-\bar{\alpha}_t}} \epsilon_\theta(x_t, t)\right)$$

### 4. Noise Prediction Loss Function

The training objective is to minimize the MSE between predicted and actual noise:

$$\mathcal{L} = \mathbb{E}_{t, x_0, \epsilon} \left[ \left\| \epsilon - \epsilon_\theta\left(\sqrt{\bar{\alpha}_t} x_0 + \sqrt{1-\bar{\alpha}_t} \epsilon, t\right) \right\|^2 \right]$$

Where:
- $t \sim \text{Uniform}(\{1, ..., T\})$
- $x_0 \sim q(x_0)$ (data distribution)
- $\epsilon \sim \mathcal{N}(0, \mathbf{I})$

### 5. Conditioning Mechanism

The model accepts astronomical metadata (e.g., magnetic field strength $B$) as conditioning:

$$\epsilon_\theta(x_t, t, c), \quad \text{where } c = \text{embed}(B)$$

The conditioning is integrated via:
- **Time embedding**: Sinusoidal positional encoding for timestep $t$
- **Metadata embedding**: Linear projection of scalar conditioning values
- **Feature fusion**: Concatenation or adaptive normalization in UNet blocks

---

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────────┐
│                    CONDITIONAL DDPM ARCHITECTURE                │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  ┌──────────────┐     ┌─────────────────┐     ┌─────────────┐  │
│  │   Forward    │────▶│  Noisy Image    │────▶│   UNet      │  │
│  │  Diffusion   │     │   x_t at time t │     │  Denoiser   │  │
│  │   Process    │     │                 │     │             │  │
│  └──────────────┘     └─────────────────┘     └──────┬──────┘  │
│                                                      │         │
│  ┌───────────────────────────────────────────────────┘         │
│  │                                                             │
│  │  ┌─────────────┐    ┌──────────────────┐                   │
│  └──┤  Timestep   │◄───┤  Sinusoidal      │                   │
│     │ Embedding   │    │  Embedding       │                   │
│     └─────────────┘    └──────────────────┘                   │
│                                                                 │
│  ┌─────────────┐    ┌──────────────────┐                     │
│  │  Metadata   │◄───┤  Magnetic Field  │                     │
│  │ Embedding │    │  Strength (B)    │                     │
│  └─────────────┘    └──────────────────┘                     │
│                                                                 │
│  ┌─────────────────────────────────────────────────────────┐  │
│  │                    UNet Architecture                     │  │
│  │  ┌─────────┐    ┌─────────┐    ┌─────────┐             │  │
│  │  │ Encoder │───▶│  Bottleneck│───▶│ Decoder │             │  │
│  │  │ (Down)  │    │          │    │  (Up)   │             │  │
│  │  └────┬────┘    └─────────┘    └────┬────┘             │  │
│  │       │         Skip Connections      │                  │  │
│  │       └───────────────────────────────┘                  │  │
│  └─────────────────────────────────────────────────────────┘  │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

---

## Hardware Requirements

### Minimum Requirements (Single GPU Training)
- **GPU**: NVIDIA GPU with 4GB+ VRAM (e.g., GTX 1650, RTX 3050)
- **RAM**: 8GB system RAM
- **Storage**: 10GB free space for datasets and checkpoints
- **OS**: Windows 10/11, Linux (Ubuntu 18.04+), or macOS (CPU only)

### Recommended Requirements (Multi-GPU Training)
- **GPU**: 2+ NVIDIA GPUs with 8GB+ VRAM each (e.g., RTX 3080, A100)
- **RAM**: 32GB+ system RAM
- **Storage**: 50GB+ SSD storage
- **Network**: NCCL-capable interconnect for multi-node training

### Current Environment
- **GPU**: NVIDIA GeForce GTX 1650 (4GB VRAM)
- **CPU**: 12 cores
- **RAM**: 15.4 GB total
- **OS**: Windows
- **Python**: 3.12.1

---

## Installation

### 1. Clone/Setup Repository
```bash
cd "g:\NEO Projects\Deep Space Image Denoising via Conditional Diffusion Models"
```

### 2. Create Virtual Environment
```bash
python -m venv venv
```

**Windows:**
```bash
venv\Scripts\activate.bat
```

**Linux/macOS:**
```bash
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install numpy scipy matplotlib tqdm tensorboard einops
```

For CPU-only installation:
```bash
pip install torch torchvision torchaudio
pip install numpy scipy matplotlib tqdm tensorboard einops
```

### 4. Verify Installation
```bash
python -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA Available: {torch.cuda.is_available()}'); print(f'CUDA Version: {torch.version.cuda}')"
```

---

## Training Commands

### Single GPU Training

**Basic training:**
```bash
python src/train.py \
    --data_dir ./data \
    --output_dir ./outputs \
    --batch_size 4 \
    --num_epochs 100 \
    --lr 1e-4 \
    --num_timesteps 1000 \
    --schedule linear
```

**With specific GPU:**
```bash
set CUDA_VISIBLE_DEVICES=0
python src/train.py --config configs/train_config.yaml
```

### Multi-GPU Distributed Training

**Using torchrun (Recommended):**

**Windows (PowerShell):**
```powershell
torchrun --nproc_per_node=2 src/train.py `
    --data_dir ./data `
    --output_dir ./outputs `
    --batch_size 8 `
    --num_epochs 100 `
    --lr 1e-4 `
    --num_timesteps 1000 `
    --schedule cosine `
    --distributed
```

**Windows (CMD):**
```cmd
torchrun --nproc_per_node=2 src/train.py ^
    --data_dir ./data ^
    --output_dir ./outputs ^
    --batch_size 8 ^
    --num_epochs 100 ^
    --lr 1e-4 ^
    --num_timesteps 1000 ^
    --schedule cosine ^
    --distributed
```

**Linux/macOS:**
```bash
torchrun --nproc_per_node=2 --nnodes=1 src/train.py \
    --data_dir ./data \
    --output_dir ./outputs \
    --batch_size 8 \
    --num_epochs 100 \
    --lr 1e-4 \
    --num_timesteps 1000 \
    --schedule cosine \
    --distributed
```

**Multi-Node Training (2 nodes, 4 GPUs each):**
```bash
torchrun --nproc_per_node=4 --nnodes=2 --node_rank=0 --master_addr="192.168.1.100" --master_port=29500 src/train.py --distributed
```

**Using Python multiprocessing spawn:**
```bash
python -m torch.distributed.run --nproc_per_node=2 src/train.py --distributed
```

### Training Configuration File

Create `configs/train_config.yaml`:
```yaml
# Data Configuration
data_dir: "./data"
output_dir: "./outputs"
img_size: 64
batch_size: 4
num_workers: 2

# Model Configuration
in_channels: 1
out_channels: 1
base_channels: 64
channel_multiples: [1, 2, 4, 8]
num_res_blocks: 2
attention_resolutions: [16, 8]
dropout: 0.1

# Diffusion Configuration
num_timesteps: 1000
schedule: "cosine"  # or "linear"
beta_start: 0.0001
beta_end: 0.02

# Conditioning
condition_dim: 64
condition_features: ["magnetic_field_strength"]

# Training
num_epochs: 100
lr: 1.0e-4
weight_decay: 0.0
grad_clip: 1.0
save_every: 10
log_every: 100

# Distributed
distributed: false
world_size: 1
local_rank: 0
```

---

## Inference

### Single Image Denoising
```bash
python src/inference.py \
    --checkpoint ./outputs/checkpoints/best_model.pt \
    --input ./data/test/noisy_map.npy \
    --output ./results/denoised_map.npy \
    --magnetic_field 10.5 \
    --num_inference_steps 100
```

### Batch Inference
```bash
python src/inference.py \
    --checkpoint ./outputs/checkpoints/best_model.pt \
    --input_dir ./data/test/ \
    --output_dir ./results/ \
    --batch_size 16 \
    --num_inference_steps 100
```

---

## Troubleshooting

### Out of Memory (OOM) Errors
- Reduce `--batch_size` (try 2 or 1)
- Reduce image size in config
- Use gradient accumulation
- Enable mixed precision training (add `--amp` flag)

### Slow Training
- Increase `--num_workers` for data loading (max 4)
- Use SSD for data storage
- Enable `--amp` for mixed precision
- Check GPU utilization with `nvidia-smi`

### Distributed Training Issues
- Ensure all nodes can communicate over the network
- Check firewall settings for port 29500
- Verify same PyTorch version on all nodes
- Use `NCCL_DEBUG=INFO` for debugging

### NaN Loss Values
- Reduce learning rate (try 1e-5)
- Check data normalization
- Enable gradient clipping (default: 1.0)
- Verify no inf/nan values in input data

---

## References

1. Ho, J., Jain, A., & Abbeel, P. (2020). Denoising Diffusion Probabilistic Models. NeurIPS 2020.
2. Nichol, A. Q., & Dhariwal, P. (2021). Improved Denoising Diffusion Probabilistic Models. ICML 2021.
3. Dhariwal, P., & Nichol, A. (2021). Diffusion Models Beat GANs on Image Synthesis. NeurIPS 2021.

---

## Contact & Support

For issues or questions regarding this implementation:
- Check the troubleshooting section above
- Review PyTorch distributed training documentation
- Ensure your hardware meets the minimum requirements
