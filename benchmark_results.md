## WikiText-2 Benchmark Results

> Profile: tiny  
> Tokenizer: char-256  
> Training steps: 500  
> Device: cpu  
> Date: 2026-11-29T11:47:45

| Model | PPL (WikiText-2 test) | Size (MiB) | Tokens/sec |
|-------|---------------------|------------|------------|
| Ternair (ternary) | 13.10 | 0.8 | 278.5 |
| FP16 baseline | 23.37 | 26.4 | 4845.7 |

**Summary:**
- PPL overhead vs FP16: -10.28 (-44.0%)
- Size compression: 33.4×
- Speed ratio: 0.06×