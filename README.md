# TwoInOne

## Model

[model.py](model.py) defines an auto-encoder R² → R → R². The encoder and the decoder have the same six steps. They differ in their input and output sizes, in the grid S of positions (32×32 in the encoder, 1024 in the decoder) and in the number k of values per position (4 in the encoder, 2 in the decoder).

| Step | Encoder (k = 4, S = 32×32) | Decoder (k = 2, S = 1024) | Operation | Parameters (encoder / decoder) |
|---|---|---|---|---|
| x.1 | R² → R^{4×32×32} | R → R^{2×1024} | fully connected affine | 3 × 4×32×32 = 12,288 / 2 × 2×1024 = 4,096 |
| x.2 | R^{4×32×32} → R^{4×32×32} | R^{2×1024} → R^{2×1024} | exp | 0 |
| x.3 | R^{4×32×32} → R^{4×32×32} | R^{2×1024} → R^{2×1024} | pointwise affine a·z + b | 2 × 4×32×32 = 8,192 / 2 × 2×1024 = 4,096 |
| x.4 | R^{4×32×32} → R^{4×32×32} | R^{2×1024} → R^{2×1024} | 1/z | 0 |
| x.5 | R^{4×32×32} → R^{32×32} | R^{2×1024} → R^{1024} | product of the k values at each position | 0 |
| x.6 | R^{32×32} → R | R^{1024} → R² | fully connected affine | 32×32 + 1 = 1,025 / 2 × (1024 + 1) = 2,050 |

The encoder has 21,505 parameters, the decoder 10,242, together 31,747.

- **Grouping in x.5:** x.5 multiplies the k values along the first axis. Because x.1 is fully connected and x.3 is pointwise, any other way of grouping the values would only relabel the units.
- **No clamping:** exp can overflow (in float32 above about 88.7) and 1/z can divide by zero.
- **Initialization:** not specified yet. Every parameter starts as NaN, so the model outputs NaN until the initialization is set.
- **GPU:** the model runs on the GPU with torch-directml. On DirectML its forward pass agrees with a float64 reference to within 5e-7, and backward runs without falling back to the CPU.

## Requirements

Python 3.12 with the packages in [requirements.txt](requirements.txt):

```
pip install -r requirements.txt
```
