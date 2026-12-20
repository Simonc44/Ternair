## WikiText-2 Benchmark Results

> Profile: tiny  
> Tokenizer: char-256  
> Training steps: 500  
> Device: cpu  
> Date: 2026-12-20T09:15:10

| Model | PPL (WikiText-2 test) | Size (MiB) | Tokens/sec |
|-------|---------------------|------------|------------|
| Ternair (ternary) | 14.17 | 0.8 | 251.4 |
| FP16 baseline | 23.37 | 26.4 | 4222.3 |

**Summary:**
- PPL overhead vs FP16: -9.20 (-39.4%)
- Size compression: 33.4×
- Speed ratio: 0.06×