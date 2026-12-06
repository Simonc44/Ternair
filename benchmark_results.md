## WikiText-2 Benchmark Results

> Profile: tiny  
> Tokenizer: char-256  
> Training steps: 500  
> Device: cpu  
> Date: 2026-12-06T11:43:24

| Model | PPL (WikiText-2 test) | Size (MiB) | Tokens/sec |
|-------|---------------------|------------|------------|
| Ternair (ternary) | 13.55 | 0.8 | 432.8 |
| FP16 baseline | 23.39 | 26.4 | 3665.2 |

**Summary:**
- PPL overhead vs FP16: -9.84 (-42.1%)
- Size compression: 33.4×
- Speed ratio: 0.12×