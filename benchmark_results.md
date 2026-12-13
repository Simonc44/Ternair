## WikiText-2 Benchmark Results

> Profile: tiny  
> Tokenizer: char-256  
> Training steps: 500  
> Device: cpu  
> Date: 2026-12-13T17:22:05

| Model | PPL (WikiText-2 test) | Size (MiB) | Tokens/sec |
|-------|---------------------|------------|------------|
| Ternair (ternary) | 14.30 | 0.8 | 454.8 |
| FP16 baseline | 23.38 | 26.4 | 3938.6 |

**Summary:**
- PPL overhead vs FP16: -9.08 (-38.9%)
- Size compression: 33.4×
- Speed ratio: 0.12×