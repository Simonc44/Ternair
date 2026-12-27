## WikiText-2 Benchmark Results

> Profile: tiny  
> Tokenizer: char-256  
> Training steps: 500  
> Device: cpu  
> Date: 2026-12-27T10:04:08

| Model | PPL (WikiText-2 test) | Size (MiB) | Tokens/sec |
|-------|---------------------|------------|------------|
| Ternair (ternary) | 13.70 | 0.8 | 394.6 |
| FP16 baseline | 23.39 | 26.4 | 6008.6 |

**Summary:**
- PPL overhead vs FP16: -9.68 (-41.4%)
- Size compression: 33.4×
- Speed ratio: 0.07×