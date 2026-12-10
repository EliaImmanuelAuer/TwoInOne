# TwoInOne

Auto-encoders that squeeze two numbers into one: R² → R → R², trained on samples from the standard Gaussian in R².

## Training

[train.py](train.py) trains an auto-encoder on the GPU (torch-directml):

- **Data:** fresh samples from the standard Gaussian in R² for every batch.
- **Loss:** mean squared error between input and reconstruction.
- **Optimizer:** the Adam from [optim.py](optim.py) on all parameters, learning rate 1e-3 by default. optim.py is copied from PeakCount; its Adam runs entirely on DirectML, while `torch.optim.Adam` falls back to the CPU and leaks memory there.
- **Model:** `MODEL = "relu"` (the default) with `RELU_WIDTH = n` (default 1,024) selects the ReLU auto-encoder below. Both settings are recorded in `config.json`.
- **Evaluation:** the test MSE on 16,384 fixed Gaussian samples (seed 1), after every epoch (or every `EVAL_EVERY_STEPS` steps) and once before training (epoch 0).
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

![Test MSE after 20 epochs against the hidden width](comparisons/relu_width.png)

| m | n | Parameters | Test MSE: start → after 20 epochs |
|---|---|---|---|
| 0 | 1 | 11 | 1.075 → 0.996 |
| 1 | 2 | 19 | 1.195 → 0.498 |
| 2 | 4 | 35 | 1.119 → 0.339 |
| 3 | 8 | 67 | 1.008 → 0.270 |
| 4 | 16 | 131 | 1.190 → 0.220 |
| 5 | 32 | 259 | 0.971 → 0.231 |
| 6 | 64 | 515 | 1.067 → 0.211 |
| 7 | 128 | 1,027 | 0.963 → 0.204 |
| 8 | 256 | 2,051 | 1.012 → 0.199 |
| 9 | 512 | 4,099 | 1.229 → 0.197 |
| 10 | 1,024 | 8,195 | 1.009 → 0.208 |

The runs and charts are in `runs/2026-12-10_17-50-15` (n = 1) to `runs/2026-12-10_18-03-38` (n = 1,024). The test MSE per epoch of all 11 runs in one chart ([comparisons/relu_width_curves.png](comparisons/relu_width_curves.png)):

![Test MSE per epoch of the 11 ReLU runs, coloured by hidden width](comparisons/relu_width_curves.png)

- **n = 1 learns nothing useful:** 0.996 is about the MSE of always outputting (0, 0), which is 1.0.
- **Width helps up to about n = 16.** Each doubling up to there lowers the MSE noticeably: 0.50, 0.34, 0.27, 0.22. Beyond that the MSE levels off at about 0.20, and 64 times more width (n = 16 → 1,024) gains only about 0.02.
- **Most runs were still improving.** In 7 of the 11, the lowest test MSE came after the last epoch, so longer training would lower the values somewhat. The wider runs (n ≥ 128) fluctuate by about 0.01 between epochs.

## Fashion-MNIST: one TwoInOne layer in a public auto-encoder

[fashion_mnist/sudo_twoinone.py](fashion_mnist/sudo_twoinone.py) inserts the width-1,024 ReLU auto-encoder into a published Fashion-MNIST auto-encoder, halving its bottleneck from 16 to 8 numbers. Nothing is retrained.

- **Host model:** `ae_mse_adam_latent16` from [sudo-paras-shah/autoencoders-fashion-mnist](https://huggingface.co/sudo-paras-shah/autoencoders-fashion-mnist) (MIT licence), a fully connected auto-encoder 784 → 512 → 256 → **16** → 256 → 512 → 784 with ReLU, batch norm and a sigmoid output. Its architecture is rebuilt from [paras-dl-lab, lab08](https://github.com/sudo-paras-shah/paras-dl-lab/tree/main/lab08).
- **Insertion:** the 16 code values are paired as (z₁, z₂), (z₃, z₄), …, (z₁₅, z₁₆). Each value is standardized to mean 0 and variance 1 over the 60,000 training images, so that it matches the standard Gaussian TwoInOne was trained on. The TwoInOne encoder f squeezes each pair into one number; its decoder g expands it back before un-standardizing and decoding.
- **Metric:** MSE over the 28 × 28 pixels in [0, 1], on the 10,000 test images.

| Model | Bottleneck | Test MSE | Training MSE |
|---|---|---|---|
| Host model alone | 16 | 0.01011 | 0.00950 |
| With one TwoInOne layer (n = 1,024) | 8 | 0.02628 | 0.02602 |

The first test image of each class, reconstructed by the host model and by the combined model, with each reconstruction's MSE ([fashion_mnist/examples.py](fashion_mnist/examples.py)):

![The first test image of each Fashion-MNIST class, its reconstruction by the host model and by the host model with one TwoInOne layer](fashion_mnist/huggingface/examples.png)

- **The error grows by a factor of 2.6.**
- **The loss matches TwoInOne's quality on Gaussian data:** after f and g, the standardized code values are off by 0.198 on average (squared). That is about the test MSE of the n = 1,024 model on Gaussian points (0.208), so TwoInOne keeps about 80% of each pair's variance. Returning the mean code would give 1.0.
- **The host's code is not standard Gaussian:** its 16 values have means from −2.05 to 1.15 and standard deviations from 1.90 to 2.97 before standardization.
- **The GPU result is correct:** on 500 test images, GPU and CPU outputs differ by at most 3.3·10⁻⁵.

**To reproduce:** the script uses the sweep's n = 1,024 run, `runs/2026-12-10_18-03-38`, whose `model.pt` is not in git. `python train.py` with the defaults trains an equivalent run; pass its folder as an argument.

```
curl -L --create-dirs -o fashion_mnist/downloads/ae_mse_adam_latent16.pth https://huggingface.co/sudo-paras-shah/autoencoders-fashion-mnist/resolve/d4516af133bc81d300e1dc4c321584a2660f8947/ae_mse_adam_latent16.pth
python -c "from torchvision import datasets; datasets.FashionMNIST('data', download=True); datasets.FashionMNIST('data', train=False, download=True)"
python -I fashion_mnist/sudo_twoinone.py [runs/<date>_<time>]
```

The script checks the weights' SHA-256 and loads them with `torch.load(weights_only=True)`. The downloads (`fashion_mnist/downloads/`, `data/`) are ignored by git.

**On Hugging Face:** the combined model is published as [EliaImmanuelAuer/autoencoders-fashion-mnist-two-in-one](https://huggingface.co/EliaImmanuelAuer/autoencoders-fashion-mnist-two-in-one): `model.safetensors` with all weights and code statistics, and a plain-PyTorch `modeling.py`. [fashion_mnist/export_huggingface.py](fashion_mnist/export_huggingface.py) writes the weights file and checks that it gives the same test MSE; the other published files are in [fashion_mnist/huggingface/](fashion_mnist/huggingface/).

## Requirements

Python 3.12 with the packages in [requirements.txt](requirements.txt):

```
pip install -r requirements.txt
```
