# Deep-Generative-AI-Flow-Models-and-Generative-Adversarial-Networks-GANs-

---

## Overview

I implemented and compared four generative setups:

* **MAF (Normalizing Flow)** on the 2-D Moons distribution
* **GAN (non-saturating loss)** on Fashion-MNIST
* **CGAN (conditional GAN)** with a projection-style discriminator
* **WGAN-GP** (Wasserstein GAN with gradient penalty) for stable training

I trained on GPU and saved **real outputs** (sample grids + checkpoints) under model-specific folders.

### How I ran them

```bash
# Flow (MAF)
python main.py --model flow --device gpu

# GAN (non-saturating)
python main.py --model gan --out_dir gan_nonsat --device gpu

# Conditional GAN (non-saturating)
python main.py --model cgan --out_dir gan_nonsat_conditional --device gpu

# WGAN-GP
python main.py --model gan --out_dir gan_wass_gp --loss_type wasserstein_gp --device gpu
```

## Results & interpretation

### 1) MAF (Moons)

* Best validation log-likelihood (near epoch \~37): **≈ −1.177 nats**
* Average test log-likelihood after training: **≈ −1.180 nats**
* Samples: `maf/samples_epoch10.png, ... epoch50.png`

**Why this is good:** flows optimize exact log-likelihood via change-of-variables. The curve stabilized near −1.18, and the sample clouds line up with the two “moons” (not perfect, but clearly mode-covering vs. a single blob).

---

### 2) GAN (non-saturating)

* Folder: `gan_nonsat/` with grids like `fake_0050.png, fake_0100.png, …` and a checkpoint (e.g., `model_0937.pt`).
* Outputs progress from noisy blobs → recognizable clothing silhouettes.

**Take:** non-saturating loss gives healthy gradients for the generator (avoids the classic vanishing-gradient of the minimax objective). Quality improves, though it’s less stable than WGAN-GP.

---

### 3) CGAN (conditional, projection-style D)

* Folder: `gan_nonsat_conditional/` (same artifact pattern as above).
* Class-conditioning sharpens samples and makes columns/category-wise grids more coherent.

**Take:** feeding labels to **both** G and D (projection trick) acts like a learned class-specific score—cleaner structure and fewer “off-class” artifacts than the unconditional GAN.

---

### 4) WGAN-GP

* Folder: `gan_wass_gp/` with `fake_*.png` and checkpoint.
* Most **stable** training; fewer mode drops; more uniform sample quality.

**Take:** enforcing (soft) 1-Lipschitzness via the gradient penalty keeps D in a well-behaved function class, so the critic gives meaningful, smooth gradients. Visually: less flicker, better diversity.

---

## Repo navigation

* `maf/` – flow samples & losses (`samples_epoch*.png`, `train_loss.npy`, `val_loss.npy`, `checkpoint.pth.tar`, `model_best.pth.tar`)
* `gan_nonsat/`, `gan_nonsat_conditional/`, `gan_wass_gp/` – GAN sample grids `fake_*.png`, a `real.png` reference, and a `model_*.pt` checkpoint
* Code entry points: `main.py` (runs), `flow_network.py` (MAF/MADE), `network.py` (GAN/C(G)AN nets), `utils.py`
* Notebooks: `Question 1–5.ipynb` show the exact commands I ran and logs

## Note on data & weights

The original datasets and large model weights aren’t included in this repo due to size/licensing. All figures in the folders above were produced by **models I trained**.
