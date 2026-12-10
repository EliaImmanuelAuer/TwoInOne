# TwoInOne

Auto-encoders that squeeze two numbers into one: R² → R → R², trained on samples from the standard Gaussian in R².

## Training

[train.py](train.py) trains an auto-encoder on the GPU (torch-directml):

- **Data:** fresh samples from the standard Gaussian in R² for every batch.
- **Loss:** mean squared error between input and reconstruction.
- **Optimizer:** the Adam from [optim.py](optim.py) on all parameters. optim.py is copied from PeakCount; its Adam runs entirely on DirectML, while `torch.optim.Adam` falls back to the CPU and leaks memory there.
- **Model:** `MODEL = "relu"` (the default) with `RELU_WIDTH = n` (default 1,024) selects the ReLU auto-encoder below. Both settings are recorded in `config.json`.
- **Evaluation:** the model is scored on 16,384 fixed Gaussian samples (seed 1) after every epoch, or every `EVAL_EVERY_STEPS` steps, and once before training (epoch 0):
  - the test MSE;
  - the share of samples whose reconstruction lies in their own cell of a 32×32 grid of Gaussian quantiles. The cells are [g(i/32), g((i+1)/32)] × [g(j/32), g((j+1)/32)], with g the inverse CDF of the standard Gaussian, so all 1,024 cells have equal probability.
- **Outputs:** each run writes `runs/<date>_<time>/` with `config.json`, `log.csv` (one row per evaluation), `model.pt` (the final weights, ignored by git) and `training.png`.
- **Synchronisation:** every step reads the loss, which also makes the CPU wait for the GPU. Without that, DirectML queues steps ahead and their memory piles up: about 27 MB per step, 2.7 GB after 100 steps. With it, the process stays at about 540 MB.

## ReLU auto-encoder

[relu_model.py](relu_model.py) defines an auto-encoder with hidden width n:

| Step | Encoder | Decoder |
|---|---|---|
| x.1 | affine R² → Rⁿ | affine R → Rⁿ |
| x.2 | ReLU | ReLU |
| x.3 | affine Rⁿ → R | affine Rⁿ → R² |

- **Parameters:** 4n + 1 in the encoder and 4n + 2 in the decoder.
- **Initialization:** PyTorch's default for `nn.Linear`, with seed 0.
- **Training:** train.py trains it with `MODEL = "relu"` and `RELU_WIDTH = n`.

### Width sweep: n = 1 to 1,024

11 runs, n = 2^m for m = 0…10, each 20 epochs of 400 steps of Adam 1e-3 (batch 256, fresh Gaussian samples with seed 0), evaluated after every epoch on the 16,384 fixed test samples. Each run took 1.1–2.0 minutes. [analysis/relu_width.py](analysis/relu_width.py) collects them into [comparisons/relu_width.csv](comparisons/relu_width.csv) and the chart below.

![Test MSE and share of reconstructions outside their cell against the hidden width](comparisons/relu_width.png)

The chart's lower dashed line is the MSE of replacing every sample by the centre (g((i+½)/32), g((j+½)/32)) of its own cell: 0.0104 on these test samples, 0.009820 in exact theory.

| m | n | Parameters | Test MSE: start → after 20 epochs (lowest) | Reconstruction in its cell |
|---|---|---|---|---|
| 0 | 1 | 11 | 1.075 → 0.996 (0.996) | 0.10% |
| 1 | 2 | 19 | 1.195 → 0.498 | 3.31% |
| 2 | 4 | 35 | 1.119 → 0.339 | 4.61% |
| 3 | 8 | 67 | 1.008 → 0.270 | 3.74% |
| 4 | 16 | 131 | 1.190 → 0.220 | 5.13% |
| 5 | 32 | 259 | 0.971 → 0.231 | 2.81% |
| 6 | 64 | 515 | 1.067 → 0.211 | 3.41% |
| 7 | 128 | 1,027 | 0.963 → 0.204 (0.202) | 4.20% |
| 8 | 256 | 2,051 | 1.012 → 0.199 (0.197) | 3.09% |
| 9 | 512 | 4,099 | 1.229 → 0.197 | 3.36% |
| 10 | 1,024 | 8,195 | 1.009 → 0.208 (0.193) | 2.81% |

The runs and charts are in `runs/2026-12-10_17-50-15` (n = 1) to `runs/2026-12-10_18-03-38` (n = 1,024). The test MSE per epoch of all 11 runs in one chart ([comparisons/relu_width_curves.png](comparisons/relu_width_curves.png)):

![Test MSE per epoch of the 11 ReLU runs, coloured by hidden width](comparisons/relu_width_curves.png)

- **n = 1 learns nothing useful:** 0.996 is about the MSE of always outputting (0, 0), which is 1.0.
- **Width helps up to about n = 16.** Each doubling up to there lowers the MSE noticeably: 0.50, 0.34, 0.27, 0.22. Beyond that the MSE levels off at about 0.20, and 64 times more width (n = 16 → 1,024) gains only about 0.02.
- **Most runs were still improving.** In 7 of the 11, the lowest test MSE came after the last epoch, so longer training would lower the values somewhat. The wider runs (n ≥ 128) fluctuate by about 0.01 between epochs.
- **The cells aren't learned:** only 3–5% of the reconstructions lie in their own cell of the 32×32 Gaussian-quantile grid. The ReLU auto-encoder finds a much coarser way to squeeze two numbers into one within 20 epochs.

## Requirements

Python 3.12 with the packages in [requirements.txt](requirements.txt):

```
pip install -r requirements.txt
```
