# TwoInOne

## Model

[model.py](model.py) defines an auto-encoder R² → R → R². The encoder and the decoder have the same six steps and differ only in their input and output sizes.

| Step | Encoder | Decoder | Operation | Parameters (encoder / decoder) |
|---|---|---|---|---|
| x.1 | R² → R^{2×32×32} | R → R^{2×32×32} | fully connected affine | 3 × 2×32×32 = 6,144 / 2 × 2×32×32 = 4,096 |
| x.2 | R^{2×32×32} → R^{2×32×32} | same | exp | 0 |
| x.3 | R^{2×32×32} → R^{2×32×32} | same | pointwise affine a·z + b | 2 × 2×32×32 = 4,096 |
| x.4 | R^{2×32×32} → R^{2×32×32} | same | 1/z | 0 |
| x.5 | R^{2×32×32} → R^{32×32} | same | product of the two values at each position | 0 |
| x.6 | R^{32×32} → R | R^{32×32} → R² | fully connected affine | 32×32 + 1 = 1,025 / 2 × (32×32 + 1) = 2,050 |

The encoder has 11,265 parameters, the decoder 10,242, together 21,507.

- **Pairing in x.5:** x.5 multiplies the two values along the first axis. Because x.1 is fully connected and x.3 is pointwise, any other way of pairing the values would only relabel the units.
- **No clamping:** exp can overflow (in float32 above about 88.7) and 1/z can divide by zero.
- **Initialization:** not specified yet. Every parameter starts as NaN, so the model outputs NaN until the initialization is set.
- **GPU:** the model runs on the GPU with torch-directml. On DirectML its forward pass agrees with a float64 reference to within 4e-7, and backward runs without falling back to the CPU.

## Requirements

Python 3.12 with the packages in [requirements.txt](requirements.txt):

```
pip install -r requirements.txt
```
