# ai-infra-journey

My 12-week AI infrastructure study log (2026.12 – 2027.03): PyTorch internals, CUDA / Triton, distributed training, model internals and LLM inference systems.

Each week has its own folder with code and experiments; `notes/` holds one summary per week.

| Week | Topic |
|---|---|
| W01 | PyTorch internals: tensors, strides, autograd, training loop |
| W02 | LLaMA-style Transformer from scratch, model accounting |
| W03 | GPU architecture, first CUDA kernels |
| W04 | SGEMM optimization, Nsight profiling, PyTorch extensions |
| W05 | Triton, FlashAttention, torch.compile |
| W06–W07 | Distributed training from scratch → [mini-parallel] |
| W08–W12 | LLM inference engine → [text2sql-inference-opt] |

## Environment

Python 3.14, CPU-only PyTorch (local machine has no NVIDIA GPU; CUDA work runs on cloud GPUs).

```
python -m venv .venv
.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python.exe -m pip install numpy matplotlib pytest
```
