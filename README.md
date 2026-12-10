# TwoInOne

## Model

[model.py](model.py) defines an auto-encoder R² → R → R². The encoder and the decoder have the same six steps. They differ in their input and output sizes, in the grid S of positions (32×32 in the encoder, 1024 in the decoder), in the number k of values per position (4 in the encoder, 2 in the decoder) and in the number C of constant zeros that x.2 inserts after exp (128 in the encoder, none in the decoder).

| Step | Encoder (k = 4, S = 32×32, C = 128) | Decoder (k = 2, S = 1024, C = 0) | Operation | Parameters (encoder / decoder) |
|---|---|---|---|---|
| x.1 | R² → R^{4×32×32 − 128} | R → R^{2×1024} | fully connected affine | 3 × (4×32×32 − 128) = 11,904 / 2 × 2×1024 = 4,096 |
| x.2 | R^{4×32×32 − 128} → R^{4×32×32} | R^{2×1024} → R^{2×1024} | exp, then the C constant zeros inserted | 0 |
| x.3 | R^{4×32×32} → R^{4×32×32} | R^{2×1024} → R^{2×1024} | pointwise affine a·z + b | 2 × 4×32×32 = 8,192 / 2 × 2×1024 = 4,096 |
| x.4 | R^{4×32×32} → R^{4×32×32} | R^{2×1024} → R^{2×1024} | 1/z | 0 |
| x.5 | R^{4×32×32} → R^{32×32} | R^{2×1024} → R^{1024} | product of the k values at each position | 0 |
| x.6 | R^{32×32} → R | R^{1024} → R² | fully connected affine | 32×32 + 1 = 1,025 / 2 × (1024 + 1) = 2,050 |

The encoder has 21,121 parameters, the decoder 10,242, together 31,363.

- **Grouping in x.5:** x.5 multiplies the k values along the first axis. Because x.1 is fully connected and x.3 is pointwise, any other way of grouping the values would only relabel the units.
- **Rescaled encoder shifts** (since 9846792; they replace the normalization of steps 1.6 and 2.6 used from 31b32f3 to 4a7ee2f). The encoder's step-1.3 shifts are stored as b = b₀ + δ/(4(f + ½)) at cell (i, j), with f = f(i, j) = 32i + j.
  - **Parameters:** b₀ = 1 is a fixed buffer, and δ is trained, starting at 0. Mathematically this is b = b'/(4(f + ½)), with b' stored as offset plus trainable part. b' would reach about 4,094, where float32 numbers are up to 4.9e-4 apart and Adam steps of 1e-4 would be lost.
  - **Why:** inside cell (i, j) the code is (f + ½)/(b₁b₂b₃b₄). So per shift its squared slope is about (f + ½)², up to about 10⁶ for f ≈ 1,000. Per δ it is about 1/16, the same in every cell.
  - **Measured (code sensitivity per cell, a = 2¹⁰):** 2.3e-4 in every region of the grid, against 9.5 (row 1) to 3,580 (row 30) without the rescaling. An Adam step δ moves the code inside a cell by δ/4.
  - **What it doesn't do:** the shifts still move the codes inside their own cells, just evenly and slowly. With the normalization that effect was exactly 0.
  - **The other parameters of steps 1.1 and 1.3 are not rescaled.** Without the normalization, their rare samples near cell edges move the code by (f + ½) times the edge's slope. Their largest sensitivities are therefore much higher than with the normalization: step-1.1 weights up to 5.8e4 (normalized: 83), step-1.3 scales up to 2.2e4 (normalized: 32).
  - **Checks:**
    - At a = 2¹⁰ the outputs on DirectML are bit-identical to c952ed9 (no normalization, no rescaling).
    - The δ gradients equal the old shift gradients divided by 4(f + ½), within 6e-14.
    - `gradcheck` passes in float64.
    - Memory stays at 538–540 MB during training with evaluations.
  - **Decoder** (since 5063fce): its step-2.3 shifts are stored the same way, as b = 1 + δ/(|g_k|/32).
    - **The factor:** |g_k| = √(g_x² + g_y²) is the length of decoder cell k's output, from 0.055 (middle) to 3.05 (corners). Inside the cell the outputs are g_k/(b₁b₂), so one δ moves them by 32 for the samples coded into cell k.
    - **Sensitivity:** those samples are about 1/1,024 of all samples, so averaged over all samples each δ's sensitivity is about 32²/1,024 = 1. Measured median 0.99, with a range of 0.24–2.2 that only reflects how many samples land in each cell.
    - **History:** from 9f1f5dc the constant was 2 (the number of values multiplied per position). That gave sensitivity 1/4 × 1/1,024 = 2.4e-4. Before that the decoder shifts weren't rescaled at all: median 1.3e-3, with a 12-fold spread that depended on the cell.
    - **Caution for training:** in the middle cell (|g_k| = 0.055), one Adam step of 1e-4 changes b by about 6%. About 17 steps in the same direction would bring b near 0, where 1/z has its pole.
  - **The encoder's constant 4** is the number of values multiplied per position. Then moving all four shifts of a cell together by one unit of δ moves its code by one unit, in every cell.
  - **Old weight files:** the divisors are stored in the state dict, so weights saved between 9f1f5dc and 5063fce still load, with their own divisor. Weights from before 9846792 (encoder rescaling) or 9f1f5dc (decoder rescaling) are refused.
- **Overflow-free form:** steps x.2 to x.4 together compute 1/(s·eᵘ + b). Where u > 0 the model uses the identical form e⁻ᵘ/(s + b·e⁻ᵘ), so exp never sees a positive argument and can't overflow. The model picks the numerator and the denominator separately and divides once, and it takes −|u| with `where` (not `abs`, which has gradient 0 at u = 0).
- **Constant zeros:** the encoder's 128 constant zeros are the values at the edge of the grid: value 1 at i = 0, value 2 at i = 31, value 3 at j = 0 and value 4 at j = 31 (counting the four values from 1). These are the values whose step-1.1 bias would be −∞ under the initialization below.
  - x.1 produces only the other 3,968 values, in row-major order.
  - x.3 stays complete. Its 128 scales at the constant zeros multiply 0, so they have no effect and their gradient is exactly 0. The shifts b there still matter, since the factor becomes 1/b.
  - The zeros are inserted with a small autograd function whose backward is an `index_select`. Autograd's own backward of `index_select` is `index_add`, which DirectML runs on the CPU.
- **Step 2.6's weights are stored divided by 32** (since 4a7ee2f). The model uses w = 32·φ and trains φ = w/32. The function is unchanged, and so are the parameter counts.
  - **Offset** (since 4c04558): φ = φ₀ + Δφ. φ₀ is a fixed buffer with the initial weights divided by 32 (`decoder.weight_base`, at most 0.067), and Δφ is trained, starting at 0 (`decoder.outer.weight`). Outputs and gradients are bit-identical to before. Weights saved before 4c04558 are refused on loading.
  - **Why:** each weight w_{o,k} moves output o of the samples coded into cell k with slope 1, and that's about 1/1,024 of the samples. So its sensitivity, the mean squared slope of the output, is about 1/1,024: the share of codes in cell k, exactly, as measured. With the factor 32, φ's sensitivity is about 1 (measured median 0.94), like step 2.6's biases.
  - **For Adam** this is the same as a 32 times larger learning rate for these weights: one step moves w by about 32 × lr.
  - **Old weight files:** the factor is stored as a buffer (`weight_scale`, 1 in the encoder). Weights saved before this change are therefore refused on loading, instead of loading with 32-fold outputs.
  - **Checks:** on DirectML the outputs are bit-identical to before, and the gradients of the stored step-2.6 weights are exactly 32 times the old ones.
- **No clamping:** nothing is clamped. 1/z can divide by zero if s·eᵘ + b = 0.
- **GPU:** the model runs on the GPU with torch-directml, without falling back to the CPU in forward or backward.

## Initialization

Let a be the sharpness, let g be the inverse CDF of the standard Gaussian, and let f(i, j) = 32i + j be the lexicographic ordering of the 32×32 grid.

**The default is a = 2¹⁰ = 1,024** (since a2acba3; before: a = 128, then a = 2²⁴ from f20a65e).
- **The trade-off:** a larger a starts closer to the own-centre MSE: no test sample gets a wrong code from 2²⁴ on (see "Sharpness of the initialization" below). But the steps then saturate, and the gradients vanish.
- **Gradient density by a,** at the initialization over 50 batches of 256:

  | a | Encoder gradient nonzero in | Mean nonzero encoder entries per batch |
  |---|---|---|
  | 2¹⁰ | 100% of batches | 239 |
  | 2¹¹ | 68% | 48 |
  | 2¹² | 26% | 9 |
  | 2¹³ | 6% | 1.5 |
  | 2¹⁴ and larger | none | 0 |

  At 2²⁴ only the decoder's output layer (step 2.6) gets gradients.
- **Why the encoder needs two coincidences:** an encoder parameter only gets a gradient if a sample lies within the encoder's soft band around a cell edge (about 88/a wide; beyond it e^(−|u|) underflows in float32), *and* its blended code lies within the decoder's band around an integer. Otherwise the decoder's slope dŷ/dcode is exactly 0.
- **At the default 2¹⁰,** the untrained model scores test MSE 0.069525, with 92.91% of codes in their cell. With and without the normalization the value is the same. With the normalization, every part of the model got nonzero gradients, but few and small: on one batch, 83 of the 4,096 shifts of step 1.3, with a largest encoder gradient of about 1.4e-6. The gradient-density table above was also measured with the normalization.
- **Older measurements:** everything below that was measured before f20a65e, including all training runs, used a = 128.

| Step | Initialization |
|---|---|
| 1.1 | (x, y) ↦ (−a(x − g(i/32)), −a(g((i+1)/32) − x), −a(y − g(j/32)), −a(g((j+1)/32) − y)) at position (i, j), for the 3,968 values that aren't constant zeros |
| 1.3 | z ↦ z + 1 |
| 1.6 | Σ_{i,j} z_{i,j} (f(i, j) + ½) |
| 2.1 | c ↦ (−a(c − k), −a((k+1) − c)) at position k |
| 2.3 | z ↦ z + 1 |
| 2.6 | Σ_k z_k g((f⁻¹(k) + ½)/32), with g applied to i and j separately: the first output from i, the second from j |

**What this does.** After exp, +1 and 1/z, every value is a logistic step 1/(1 + e^u). In the encoder, the product at (i, j) is then a soft indicator of the cell [g(i/32), g((i+1)/32)] × [g(j/32), g((j+1)/32)] of a grid of Gaussian quantiles, so the code is about f(i, j) + ½. In the decoder, the product at k is a soft indicator of (k, k+1), which maps the code back to the middle of the cell (in quantile terms).

- **Edges of the grid:** since g(0) = −∞ and g(1) = +∞, the formula for step 1.1 would give a bias of −∞ to 128 of the 4,096 values, and exp of them would be 0. Those are exactly the constant zeros of step 1.2. Their factor is then 1/b = 1.
  - Before c952ed9 they were stored as −∞ biases.
  - The current model computes the same function: on DirectML its outputs and gradients are bit-identical to the last version with −∞ biases (8a450be).
- **Biases of 1.6 and 2.6:** these are 0.

**With the normalization** (31b32f3), measured on DirectML on the 16,384 fixed test samples:

- **Products:** at the initialization, the encoder's products sum to between 1.0000 and 1.0001 for every sample, and the decoder's to exactly 1 for codes between 0 and 1,024. The products almost exactly partition unity, so the normalization barely changes the model.
  - Test MSE 0.436553 (before: 0.436337).
  - Code in its cell 41.58% (before: 41.61%).
- **Checks:**
  - It agrees with a literal float64 reference (products, then Σ z·w / Σ z + bias): within 2.3e-4 for the encoder on codes up to 1,023.5, and within 3.1e-7 for the decoder on codes in [−0.6, 1,024.6].
  - `gradcheck` passes in float64 for a small network with constant zeros.
  - Backward gives finite gradients, and nothing falls back to the CPU.
- **Performance:** forward plus backward takes 81 ms at batch 256, and the process stays at 543 MB during training with evaluations.

**Measured on DirectML before the normalization** (`model.py` at c952ed9; 200,000 samples from the standard Gaussian in R², seed 0):

- **Parameters:** all match an element-by-element float64 construction from the formulas above, up to float32 rounding.
- **Forward pass:** it agrees with a float64 reference to within 3.3e-4 on codes up to 1,024 (about 3e-7 relative). There is no NaN.
- **Cell centres:** at the centres of the 1,024 cells, the code is within 0.045 of f(i, j) + ½ and the reconstruction is the centre to within 6e-8.
- **Gaussian samples:** only 41.9% of the samples get a code within ½ of their cell's f(i, j) + ½, and 40.5% are reconstructed as the centre of their own cell.
  - The steps are soft. Near the middle of the grid a cell is about 0.078 wide, so a = 128 gives a(width/2) ≈ 5.
  - Near a cell edge, the code mixes the values of neighbouring cells, which differ by 1 in j and by 32 in i. The decoder then puts the sample into a different cell.
  - The median distance between input and reconstruction is 0.158, and the largest is 6.36.
- **Gradients:** finite everywhere. Backward on 4,096 samples gave no NaN or ∞ in any gradient.
  - Before the overflow-free form (93dc29c) every gradient of the encoder was NaN, because with a = 128 nearly every unit is far outside its cell, so u > 88.7.
- **Single units:** for a single unit, the value and dz/du, dz/ds, dz/db match the closed forms. The test used u = 0, ±1e-7, ±0.5, ±10, ±88, ±89, ±200, ±10⁴, −∞ and 2,000 random u in [−300, 300], with s and b drawn from [0.5, 2]. The largest relative error is 6.5e-6 in float32 on DirectML and 4.7e-16 in float64 on the CPU.
- **Float32 precision:** on the full model, DirectML gradients differ from float64 gradients by up to about 1% of the largest gradient. Float32 on the CPU differs by the same amount, so this is float32 rounding, not DirectML.
  - The decoder computes u = −a(c − k) with codes c up to 1,024. a·c ≈ 131,072 has a float32 spacing of 0.016, and the code itself carries an error of about 3e-4, which becomes about 0.04 in u.

### Sharpness of the initialization

[analysis/sharpness_init.py](analysis/sharpness_init.py) scores the untrained model for a = 2^b, b = 7…40, on the 16,384 fixed test samples (normalized model, 31b32f3).
- **Reference:** the own-centre MSE, the MSE of replacing every sample by its own cell's centre: 0.010364 on these samples, 0.009820 in exact theory.
- **Precision:** the model runs on the GPU, and its reconstructions are scored in float64 on the CPU, so the small differences to the reference aren't lost in float32 sums.
- **Chart:** all six measures share one logarithmic y-axis.

![Six measures of the untrained model against b](comparisons/sharpness_init.png)

| b | a | Test MSE | Test MSE − own-centre MSE | Factor | Factor − 1 | 1 − code in its cell |
|---|---|---|---|---|---|---|
| 7 | 128 (default) | 0.4366 | 0.426 | 42.1 | 41.1 | 58.4% |
| 10 | 1,024 | 0.0695 | 0.0592 | 6.71 | 5.71 | 7.1% |
| 13 | 8,192 | 0.0161 | 0.00574 | 1.55 | 0.554 | 0.92% |
| 16 | 65,536 | 0.0114 | 0.00103 | 1.099 | 0.0993 | 0.15% |
| 20 | 1,048,576 | 0.01071 | 3.42e-4 | 1.033 | 0.0330 | 0.018% (3 samples) |
| 23 | 8,388,608 | 0.010365 | 1.31e-6 | 1.000127 | 1.27e-4 | 1 sample |
| 24–40 | ≥ 16,777,216 | 0.010364 | 8.08e-10 | 1.00000008 | 7.79e-8 | 0 |

All values, including ln(factor), are in [comparisons/sharpness_init.csv](comparisons/sharpness_init.csv).

- **The share of wrong codes halves with every step of b** up to b = 20. A sample gets a wrong code only in a band around a cell edge whose width is about 1/a.
- **The other measures follow.** The test MSE is within 20% of the own-centre MSE from b = 14 on and within 3.3% at b = 20. The difference to the own-centre MSE and factor − 1 fall like the wrong share.
- **At b = 21 and 22 the values jump** (factor − 1 = 0.0136, then 0.0296). With only 2 wrong samples each, the result depends on which samples are wrong and how far their codes land.
- **From b = 24 on no test sample gets a wrong code,** and all measures are constant up to b = 40.
  - The remaining difference to the own-centre MSE is 8.0765e-10. Replacing the exact centres by their float32-rounded values raises the own-centre MSE by exactly that amount.
  - So from b = 24 on the untrained model *is* the own-centre assignment, up to float32 rounding of the centres.
  - The soft band (about 1/a wide) is then narrower than the float32 spacing of the inputs, which is about 1.2e-7 near 1.
- **ln(factor) and factor − 1 coincide** once the factor is close to 1, since ln(1 + x) ≈ x. ln(factor) is drawn dashed so both stay visible. At b = 7 they differ: ln 42.1 = 3.74 against 41.1.
- **The reconstruction share equals the code share** to within 0.03 percentage points at every b, so all remaining error comes from the encoder's soft edges.
- **Float32 doesn't break anything up to b = 40.** Since a = 2^b, multiplying by a is exact in float32, and no NaN occurs.
- **Training is untested at larger a.** Each parameter's effect is then confined to a narrower band, so sensitivities grow and fewer samples per step fall into a band. Beyond b ≈ 24 the steps are effectively hard, and their gradients are 0 almost everywhere.

**Up to b = 256:** `python analysis/sharpness_init.py wide` computes b = 7…256 ([comparisons/sharpness_init_256.csv](comparisons/sharpness_init_256.csv)) and draws factor − 1 and 1 − code in its cell. The chart uses the same scale per unit of b and per decade as the chart above, so it is wider (63.6 × 6.6 inches; scroll sideways or open the image at full size):

[![Factor − 1 and share of wrong codes for b = 7 to 256; data up to b = 118, shaded beyond where a overflows float32](comparisons/sharpness_init_256.png)](comparisons/sharpness_init_256.png)

- **Float32 limit:** the model as defined only exists in float32 up to b = 118. float32's largest value is about 2¹²⁸.
  - The decoder's biases a·k (k up to 1,024 = 2¹⁰) overflow from b = 118. At b = 118 only the last one is −∞, and that factor is then exactly 1, so the results are still correct.
  - From b = 119 more of them are infinite, and the reconstructions are NaN.
  - From b = 128 the weights ±a overflow too, and the codes are NaN as well.
  - The chart shades b ≥ 119.
- **b = 24 to 118:** the values are constant at the float32 floor described above.
- **Higher b would need** float64, which DirectML doesn't support, or clamping, which the model deliberately avoids.

## Training

[train.py](train.py) trains the auto-encoder on the GPU:

- **Data:** fresh samples from the standard Gaussian in R² for every batch.
- **Loss:** mean squared error between input and reconstruction.
- **Optimizer:** the Adam from [optim.py](optim.py) on all parameters. optim.py is copied from PeakCount; its Adam runs entirely on DirectML, while `torch.optim.Adam` falls back to the CPU and leaks memory there.
- **Evaluation:** after every epoch, and once before training as epoch 0, the model is scored on 16,384 fixed Gaussian samples (seed 1):
  - the test MSE;
  - the share of samples whose code is within ½ of their own cell's f(i, j) + ½;
  - the share whose reconstruction lies in their own cell.
- **Outputs:** each run writes `runs/<date>_<time>/` with `config.json`, `log.csv` (one row per epoch), `model.pt` (the final weights, ignored by git) and `training.png`.
- **Synchronisation:** every step reads the loss, which also makes the CPU wait for the GPU. Without that, DirectML queues steps ahead, and their memory piles up: about 27 MB per step, 2.7 GB after 100 steps. With it, the process stays at about 540 MB.

Run with `python train.py`.

### First run: 20 epochs, Adam 1e-4, all parameters

This run and the next one used the model *before* the normalization of step x.6 (`model.py` at 54c5c1c and 5d6493a).

Run [2026-12-07_20-42-01](runs/2026-12-07_20-42-01): 20 epochs of 102,400 samples, batch 256 (8,000 steps), learning rate 1e-4. It took 15.3 minutes.

![Test and training MSE, and the shares of test samples in their own cell, per epoch](runs/2026-12-07_20-42-01/training.png)

| Epoch | Test MSE | Code in its cell | Reconstruction in its cell |
|---|---|---|---|
| 0 (initialization) | 0.4363 | 41.6% | 41.6% |
| 1 | 0.6544 | 14.4% | 14.1% |
| 5 | 0.5922 | 10.5% | 9.8% |
| 10 | 0.5648 | 9.3% | 8.2% |
| 20 | 0.5235 | 8.2% | 7.1% |

Training made the model worse than its initialization. After the first epoch the test MSE jumped from 0.436 to 0.654, then fell slowly, but after 20 epochs it was still 0.524. The cell shares never recovered from their drop to about 14%.

A comparison of the final weights with the initialization shows why:

- **Step 1.3 is the problem.** Inside its cell, each of the encoder's four factors is 1/b, so the code is about (f(i, j) + ½)/(b₁b₂b₃b₄).
  - Adam moved the shifts b by at most 3% (to between 0.969 and 1.030). That puts the in-cell factor 1/(b₁b₂b₃b₄) between 0.894 and 1.131.
  - In 90.3% of the cells, the code inside the cell is now more than ½ away from f(i, j) + ½, by a median of 6 cells.
  - Adam moves every parameter by about the learning rate per step, regardless of how strongly the output reacts. Here that is a relative change of the shifts multiplied by codes of up to 1,024.
- **The decoder adapts to blurred codes.** Its output weights (step 2.6) moved by a median of 0.11 and its shifts (step 2.3) by a median of 0.08. It then predicts closer to the mean, which lowers the MSE again without restoring the cells.
- **The biases of step 2.1 don't move.** Their median change is exactly 0. These biases are up to 131,072, where float32 numbers are 0.0078 to 0.0156 apart, so an Adam step of about 1e-4 is lost in rounding.
- **Short probes before the run** (300 steps each, test MSE at step 300):

  | Variant | Test MSE |
  |---|---|
  | All parameters, lr 1e-3 | 0.763 |
  | All parameters, lr 1e-4 | 0.651 |
  | All parameters, lr 1e-5 | 0.484 |
  | All parameters, lr 1e-6 | 0.437 (flat) |
  | Step 1.3 frozen, lr 1e-3 | 0.473 |
  | Only steps 1.6 and 2.6 trained, lr 1e-3 | 0.416 (still falling) |

### The first 800 steps, evaluated after every step

Run [2026-12-07_21-17-31](runs/2026-12-07_21-17-31) repeats the first run's first two epochs (800 steps of 400 per epoch), with the same settings and seed. It evaluates after every step (`EVAL_EVERY_STEPS = 1`). To keep the run at 10.9 minutes, it uses only the first 4,096 of the 16,384 test samples.

- **Exact repetition:** its final weights score exactly as the first run did after epoch 2 on all 16,384 test samples: test MSE 0.624211, code in its cell 13.36%, reconstruction in its cell 12.88%. So the curves below show what happened inside the first run's first two epochs.
- **Training MSE in the chart:** here it is each step's batch MSE, computed before that step's update. The test metrics come after the update.

![Test MSE and batch MSE, and the shares of test samples in their own cell, per step](runs/2026-12-07_21-17-31/training.png)

| Step | Test MSE (4,096 samples) | Code in its cell |
|---|---|---|
| 0 (initialization) | 0.4362 | 41.2% |
| 1 | 0.4456 | 40.7% |
| 10 | 0.5276 | 30.5% |
| 25 | 0.6076 | 25.8% |
| 100 | 0.6285 | 19.6% |
| 400 | 0.6537 | 14.8% |
| 800 | 0.6578 | 13.6% |

- **The damage happens in the first few dozen steps.** The test MSE gets worse from the very first step. After 25 steps it is 0.608, already most of the way to its plateau. The share of codes in their own cell halves within about 50 steps (41.2% → 22.4%), falls below 20% at step 91 and below 15% at step 398.
- **The rest drifts slowly.** The test MSE peaks at 0.697 at step 276, then stays between 0.647 and 0.681 from step 401 to 800. The cell share keeps sinking slowly.
- **The batch MSE is noisy:** standard deviation 0.092 around a mean of 0.630 over steps 1–800, since each batch has only 256 samples. The test MSE is much smoother.
- **The reconstruction share follows the code share closely throughout**, so almost every sample that loses its code's cell also lands in the wrong cell after decoding.

### Short probes with the normalization

The same 300-step probes as before the normalization (batch 256, fresh Gaussian samples with seed 0), with the normalized model (31b32f3). Values are test MSE / code in its cell, on all 16,384 fixed test samples:

| Optimizer | Step 0 | Step 50 | Step 100 | Step 300 | Before the normalization, step 300 |
|---|---|---|---|---|---|
| Adam 1e-4, all parameters | 0.4366 / 41.6% | 0.4354 / 41.6% | 0.4347 / 41.6% | 0.4320 / 41.6% | 0.651 / 16.6% |
| Adam 1e-3, all parameters | 0.4366 / 41.6% | 0.4333 / 41.5% | 0.4270 / 41.6% | **0.4045 / 41.9%** | 0.763 |
| SGD 1e-7, momentum 0.9 | 0.4366 / 41.6% | 0.4366 / 41.6% | 0.4366 / 41.6% | 0.4366 / 41.6% | 0.423 / 40.8% |

- **Adam improves with the normalization.** The test MSE falls from the first steps, and the share of codes in their cell holds, at 1e-3 even rising slightly.
- **SGD at 1e-7 now does nothing.** SGD's steps are proportional to the gradients, and the normalization shrank the largest ones (16 batches of 256 at the initialization):
  - step-1.3 shifts: mean |g| from 0.111 to 0.00095, max from 390 to 1.14;
  - step-1.1 weights: mean |g| from 6.7e-3 to 1.3e-4.

### 20 epochs with the normalization, Adam 1e-4

Run [2026-12-07_22-54-54](runs/2026-12-07_22-54-54) has the same settings as the first run, so the two differ only in the normalization of steps 1.6 and 2.6 (`model.py` at 200b25b): Adam 1e-4 on all parameters, 20 epochs of 400 steps, batch 256. It took 11.9 minutes.

![Test and training MSE, and the shares of test samples in their own cell, per epoch](runs/2026-12-07_22-54-54/training.png)

| Epoch | Test MSE | Code in its cell | Reconstruction in its cell |
|---|---|---|---|
| 0 (initialization) | 0.4366 | 41.6% | 41.6% |
| 5 | 0.4161 | 41.7% | 41.5% |
| 7 | 0.4107 | 41.8% | 41.4% |
| 10 | 0.4005 | 41.8% | 36.9% |
| 20 | 0.3745 | 42.1% | 24.8% |

- **Training now improves the model.** The test MSE fell in every epoch, from 0.4366 to 0.3745 (−14%), and was still falling at the end. Without the normalization it had jumped to 0.654 and ended at 0.524.
- **The codes stay correct.** The share of codes within ½ of their cell's value rose slightly, from 41.6% to 42.1%.
- **Reconstructions leave their cells.** Their share held at about 41.5% for 7 epochs, then fell steadily to 24.8%. The decoder moves its y outputs toward 0. At the 1,024 cell-centre codes k + ½, after epoch 20:
  - **y moves, x doesn't.** The x output (row i) moved by a median of 0.07 cell widths (at most 0.32) and stayed in its row for every code. The y output (column j) moved by a median of 0.69 widths (at most 1.30) and is outside its column for 63% of the codes.
  - **The direction is always toward 0:** in all 627 inner cells whose y moved by more than half a width.
  - **The shrinking is larger away from y = 0:** columns with initial |y| 0.947 now output 0.828 on average, columns with 1.676 output 1.485.
- **Why:** this is regression to the mean, which is what the MSE rewards.
  - 58% of the samples get a wrong code, mostly near an edge between two rows. There the code blends f and f + 32 and lands in a column that has nothing to do with the sample's y.
  - So for a given code, the y values of the samples behind it are spread around 0, and the MSE-optimal decoder output moves toward their mean.
  - The x values behind a code stay in its row or the neighbouring ones, so x hardly moves.
  - The difference between a cell's quantile centre and its Gaussian conditional mean is at most 0.022 cell widths, so it doesn't explain the shift.

### 20 epochs with sharpness a = 2¹⁰, Adam 1e-4

Run [2026-12-08_00-14-21](runs/2026-12-08_00-14-21) has the same settings as the previous run, apart from the new default sharpness a = 2¹⁰ instead of 128 (`model.py` at 4f8f830): Adam 1e-4 on all parameters, 20 epochs of 400 steps, batch 256. It took 12.0 minutes.

![Test and training MSE, and the shares of test samples in their own cell, per epoch](runs/2026-12-08_00-14-21/training.png)

| Epoch | Test MSE | Code in its cell | Reconstruction in its cell |
|---|---|---|---|
| 0 (initialization) | 0.069525 | 92.91% | 92.91% |
| 5 | 0.069216 | 92.93% | 92.92% |
| 10 | 0.068778 | 92.93% | 92.92% |
| 20 | 0.067757 | 92.91% | 92.90% |

- **The start is much better than with a = 128:** test MSE 0.0695 against 0.4366 (0.3745 even after 20 epochs there). It is still 6.5 times the own-centre MSE on these samples (0.010364).
- **Training improves it only a little:** −2.5% over 20 epochs, still falling slowly. The share of codes in their cell stays at 92.9%, so the cell edges don't move noticeably.
- **The training MSE (0.062–0.066) is lower than the test MSE.** It is measured on fresh samples, and the fixed test set happens to be somewhat harder: its own-centre MSE is 0.010364, against 0.009820 in theory.
- **What moved:** every parameter moved a little (medians 0.002–0.005). The largest changes are in the decoder's output layer, step 2.6, up to 0.079.
  - **x outputs (from row i)** of the outer rows moved outward, toward the Gaussian mean of their cells. Their mean distance to it fell from 0.098 to 0.033. Of the 164 x weights that moved by more than 0.005, 94.5% moved away from 0.
  - **y outputs (from column j) moved toward 0:** 96.7% of the 824 y weights that moved by more than 0.005. Their mean |value| fell from 0.791 to 0.772. This is the same regression to the mean as in the a = 128 run, now caused by the 7% of samples with wrong codes.
  - **Cell edges hardly moved.** Changes of about 0.02 in step 1.1's weights (±1,024) and biases (up to 1,907) shift the edges by only about 2e-5.
  - **Large decoder biases can't move at all.** Step 2.1's biases reach 1.05e6, where float32 numbers are about 0.06–0.12 apart.

### 20 epochs with sharpness a = 2¹⁰, Adam 1e-3

Run [2026-12-08_08-14-18](runs/2026-12-08_08-14-18) is the same as the previous run, but with learning rate 1e-3 instead of 1e-4. train.py's default stays at 1e-4; a runner set 1e-3, and `config.json` records it. It took 12.5 minutes.

![Test and training MSE, and the shares of test samples in their own cell, per epoch](runs/2026-12-08_08-14-18/training.png)

| Epoch | Test MSE | Code in its cell | Reconstruction in its cell |
|---|---|---|---|
| 0 (initialization) | 0.069525 | 92.91% | 92.91% |
| 3 (lowest MSE) | 0.067380 | 92.84% | 90.53% |
| 10 | 0.069943 | 92.63% | 86.00% |
| 20 | 0.071185 | 92.63% | 84.35% |

- **The larger learning rate makes the model worse.** The test MSE reached its lowest value of 0.06738 after epoch 3, then fluctuated between 0.0686 and 0.0715. After 20 epochs it was 0.0712, above the start (0.0695) and above the 1e-4 run (0.0678).
- **Every parameter moved about 10 times as far as at 1e-4:** medians of about 0.03 instead of 0.003, and up to about 0.2.
- **Reconstructions leave their cells.** The share of codes in their cell fell only slightly (92.9% → 92.6%), but reconstructions fell to 84.4%. At the end of the run:
  - **y outputs (step 2.6) shrank toward 0:** 87.4% of the 888 y weights that moved by more than 0.005 moved toward 0, and the mean |y| fell from 0.791 to 0.759 (at 1e-4: 0.772). For 7.6% of the inner columns, the y output moved by more than half a cell width, so samples there are reconstructed in the neighbouring cell.
  - **x outputs improved slightly:** their mean distance to the cells' Gaussian means fell from 0.0071 to 0.0054. No inner x output left its cell.
- **Comparison:** at a = 2¹⁰, lr 1e-4 is the better choice of the two. The steps of 1e-3 are too coarse for the decoder's output layer and make the test MSE jump from epoch to epoch.

### 20 epochs with rescaled shifts and no normalization, Adam 1e-4

Run [2026-12-08_10-32-23](runs/2026-12-08_10-32-23) uses the model at 5c3e195, with the same settings as the a = 2¹⁰, lr 1e-4 run (Adam 1e-4, 20 epochs of 400 steps, batch 256):
- no normalization;
- encoder shifts stored as b = 1 + δ/(4(f + ½));
- decoder shifts stored as b = 1 + δ/(|g_k|/32);
- step-2.6 weights stored divided by 32;
- a = 2¹⁰.

It took 14.9 minutes. Epochs 12, 16 and 17 took 51–60 s instead of about 41 s, because other GPU work ran at the same time. The metrics are unaffected.

![Test and training MSE, and the shares of test samples in their own cell, per epoch](runs/2026-12-08_10-32-23/training.png)

| Epoch | Test MSE | Code in its cell | Reconstruction in its cell |
|---|---|---|---|
| 0 (initialization) | 0.069525 | 92.91% | 92.91% |
| 1 | 0.068543 | 92.52% | 71.91% |
| 2 (lowest MSE) | 0.068127 | 91.88% | 69.95% |
| 10 | 0.070636 | 89.88% | 70.64% |
| 20 | 0.069981 | 89.39% | 67.51% |

- **No improvement:** the test MSE fell to 0.0681 by epoch 2, then fluctuated between 0.0682 and 0.0720. It ended at 0.0700, slightly above the start. With the normalization the comparable run reached 0.0678.
- **Reconstructions leave their cells immediately:** from 92.9% to 71.9% in the first epoch, then 67.5%. It's caused by the decoder shifts.
  - They moved by far the most: b now lies between 0.969 and 3.33 (median change 0.042).
  - A cell with b = 3.33 outputs only 1/3.33 of its centre. Most shifts grew, so the outputs shrink toward 0: mean |y| at the cell-centre codes fell from 0.791 to 0.753.
  - For 25% of the exact cell-centre codes, the decoded output now lies outside its cell.
  - This is the regression to the mean seen in the earlier runs, now carried out by the shifts. With c = 1/32 each of them has sensitivity about 1, and one Adam step changes b by up to 6%.
  - No b came near 0.
- **The codes also leave their cells, but more slowly:** from 92.9% to 89.4%.
  - The encoder shifts barely moved (b between 0.9998 and 1.0012). Their δ changed by at most 0.018, which moves codes by at most 0.005 cells.
  - So the drift must come from the other encoder parameters. They changed by medians of about 0.003, but the unscaled ones (step 1.1, step 1.3's scales) are very sensitive near cell edges. I haven't isolated which ones cause it.

## ReLU auto-encoder

[relu_model.py](relu_model.py) defines a plain auto-encoder for comparison, with hidden width n:

| Step | Encoder | Decoder |
|---|---|---|
| x.1 | affine R² → Rⁿ | affine R → Rⁿ |
| x.2 | ReLU | ReLU |
| x.3 | affine Rⁿ → R | affine Rⁿ → R² |

- **Parameters:** 4n + 1 in the encoder and 4n + 2 in the decoder.
- **Initialization:** PyTorch's default for `nn.Linear`, with seed 0.
- **Training:** train.py trains it with `MODEL = "relu"` and `RELU_WIDTH = n`; both are recorded in `config.json`. Its code has no cell meaning, so "code in its cell" is left empty.

### Width sweep: n = 1 to 1,024

11 runs, n = 2^m for m = 0…10, each 20 epochs of 400 steps of Adam 1e-3 (batch 256, fresh Gaussian samples with seed 0), evaluated after every epoch on the 16,384 fixed test samples. Each run took 1.1–2.0 minutes. [analysis/relu_width.py](analysis/relu_width.py) collects them into [comparisons/relu_width.csv](comparisons/relu_width.csv) and the chart below.

![Test MSE and share of reconstructions outside their cell against the hidden width](comparisons/relu_width.png)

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
- **Comparison with the hand-made model:** about 0.20 is roughly 3 times the untrained exp-reciprocal model at a = 2¹⁰ (0.0695) and about 19 times the own-centre MSE (0.0104), which that model reaches untrained at a ≥ 2²⁴.
- **The cells aren't learned:** only 3–5% of the reconstructions lie in their own cell of the 32×32 Gaussian-quantile grid. The ReLU auto-encoder finds a much coarser way to squeeze two numbers into one within 20 epochs.

## Requirements

Python 3.12 with the packages in [requirements.txt](requirements.txt):

```
pip install -r requirements.txt
```
