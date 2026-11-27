# Chat Completion API + Cost tokens
```
cost = (prompt_tokens - cached_tokens) × input_price   / 1,000,000
     +  cached_tokens                  × cached_price  / 1,000,000
     +  completion_tokens              × output_price  / 1,000,000
```
```
