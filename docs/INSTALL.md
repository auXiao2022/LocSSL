# Installation

## Reference environment

LocSSL was developed and the manuscript results were obtained on:

| Component       | Version                                |
|-----------------|----------------------------------------|
| GPU             | NVIDIA RTX 5090 (Blackwell, sm_120)    |
| NVIDIA driver   | 555+ (CUDA 12.8 compatible)            |
| CUDA toolkit    | 12.8                                   |
| Python          | 3.10                                   |
| PyTorch         | 2.7.0 (cu128 wheel)                    |
| torchvision     | 0.22.0 (cu128 wheel)                   |
| timm            | 1.0.11                                 |

## Quick install (RTX 5090 / CUDA 12.8)

```bash
git clone https://github.com/auXiao2022/LocSSL.git
cd LocSSL

conda env create -f environment.yml
conda activate locssl
pip install -e ".[dev]"
```

Verify the GPU / PyTorch stack:

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

## Other GPUs (A100, 4090, 3090, ...)

Replace the `torch==2.7.0+cu128` / `torchvision==0.22.0+cu128` lines in
`environment.yml` with the wheel matching your CUDA version, see
<https://pytorch.org/get-started/locally/>. The remaining dependencies do not
depend on CUDA and can be reused as-is.

For example, on CUDA 12.1:

```bash
pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu121
pip install -e ".[dev]"
```

## CPU-only (smoke testing the pipeline)

```bash
conda create -n locssl-cpu python=3.10 -y
conda activate locssl-cpu
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
pytest -q
```

CPU mode is sufficient to run the unit tests in `tests/`. End-to-end
training is GPU-only.

## Running the unit tests

```bash
pytest -q
```

The unit tests are designed to run in seconds on CPU and validate:

- the EMA momentum schedule (cosine $\tau_0 \to \tau_1$),
- mask coverage statistics (global / local),
- shape and L2 normalization of student/teacher features,
- KoLeo gradient sign and finiteness,
- pose-head output shape and quaternion unit-norm.
