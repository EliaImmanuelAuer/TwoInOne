---
license: mit
language:
- en
library_name: pytorch
datasets:
- zalando-datasets/fashion_mnist
tags:
- autoencoder
- fashion-mnist
- image-compression
base_model: sudo-paras-shah/autoencoders-fashion-mnist
---

# Fashion-MNIST auto-encoder with one TwoInOne layer (16 → 8)

A fully connected Fashion-MNIST auto-encoder whose 16-number code is squeezed into **8 numbers** by a TwoInOne layer: a small auto-encoder that compresses two numbers into one. Nothing was retrained: the model combines two separately trained auto-encoders.

| Model | Code size | Test MSE | Training MSE |
|---|---|---|---|
| Host model alone (`ae_mse_adam_latent16`) | 16 | 0.01011 | 0.00950 |
| **This model** | **8** | **0.02628** | 0.02602 |

MSE is over the 28 × 28 pixels in [0, 1], on the 10,000 test images and the 60,000 training images of Fashion-MNIST.

The first test image of each class (top), reconstructed by the host model (middle) and by this model (bottom):

![The first test image of each Fashion-MNIST class, its reconstruction by the host model and by this model](examples.png)

## Architecture

1. **Host encoder:** 784 → 512 → 256 → 16, with ReLU and batch norm. From [sudo-paras-shah/autoencoders-fashion-mnist](https://huggingface.co/sudo-paras-shah/autoencoders-fashion-mnist) (`ae_mse_adam_latent16.pth`, commit `d4516af`).
2. **Standardization:** each of the 16 code values is shifted and scaled to mean 0 and variance 1 over the 60,000 training images (the buffers `mean` and `std`).
3. **TwoInOne encoder f:** the values are paired as (z₁, z₂), (z₃, z₄), …, (z₁₅, z₁₆). f maps each pair to one number: R² → R¹⁰²⁴ → ReLU → R. Result: **8 numbers**.
4. **TwoInOne decoder g:** maps each number back to a pair: R → R¹⁰²⁴ → ReLU → R².
5. **Un-standardization** and the **host decoder:** 16 → 256 → 512 → 784, with ReLU, batch norm and a sigmoid output.

The TwoInOne auto-encoder (hidden width 1,024, 8,195 parameters) was trained on samples from the standard Gaussian in R², with Adam 1e-3 for 20 epochs of 400 steps (batch 256). Its test MSE there is 0.208 per coordinate. In this model, the standardized code values come back with an MSE of 0.198, so the layer keeps about 80% of each pair's variance. That loss raises the image MSE by a factor of 2.6.

## Usage

Needs PyTorch and safetensors. Download `model.safetensors` and `modeling.py` from this repository, then:

```python
import torch
from modeling import CombinedAutoEncoder

model = CombinedAutoEncoder.from_pretrained("model.safetensors")  # in eval mode
images = torch.rand(4, 28, 28)               # Fashion-MNIST images, pixels / 255
code = model.encode(images)                  # (4, 8)
reconstruction = model.decode(code)          # (4, 784), pixels in [0, 1]
```

The model must stay in eval mode: the batch-norm layers use their stored statistics.

## Files

- `model.safetensors`: all weights (4.4 MB): the host model under `host.`, the TwoInOne auto-encoder under `two.`, and the code statistics `mean` and `std`.
- `modeling.py`: the architecture in plain PyTorch.
- `examples.png`: the example reconstructions above.

## Source and licence

The experiment, the training of the TwoInOne auto-encoder and the export are in the GitHub repository [EliaImmanuelAuer/TwoInOne](https://github.com/EliaImmanuelAuer/TwoInOne) (`fashion_mnist/`). The host model's weights are by Paras Shah, its architecture is from [paras-dl-lab, lab08](https://github.com/sudo-paras-shah/paras-dl-lab/tree/main/lab08). Both are MIT-licensed; see `LICENSE` for both copyright notices.
