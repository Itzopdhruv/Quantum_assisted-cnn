# QA-CNN: Quantum-Assisted CNN for Brain Tumor Segmentation

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![PennyLane](https://img.shields.io/badge/PennyLane-quantum-6c3fc4.svg)](https://pennylane.ai/)

Official PyTorch implementation of **"Quantum-Assisted CNN Model for Brain Tumor Segmentation"**.

Accurate segmentation of brain tumour sub-regions on multimodal MRI is essential for diagnosis and treatment planning, but manual annotation is slow and varies between observers. **QA-CNN** is a hybrid quantum-classical 3D convolutional network for automated, multi-class volumetric brain tumour segmentation. A 3D CNN encoder extracts volumetric features, a **6-qubit variational quantum circuit** runs in parallel with a classical projection at the bottleneck, and a **balanced hybrid fusion** module combines the two before a progressive 3D decoder reconstructs the full-resolution segmentation.

---

## Key Contributions

* **Volumetric 3D processing**: the network works on `128 × 128 × 128` multimodal sub-volumes (T1, T1ce, T2, FLAIR), so no through-plane context is lost.
* **Parallel quantum-classical bottleneck**: a 6-qubit, 2-layer variational quantum circuit (36 trainable parameters, 100 shots) runs alongside a classical MLP.
* **Balanced hybrid fusion**: the attention weights of the two branches are normalised to sum to one, so neither branch dominates.
* **Channel-wise modulation**: the fused 512-D vector re-weights the channels of the `8³ × 512` bottleneck before decoding.
* **Full-volume inference**: Gaussian-weighted sliding-window inference over the native `240 × 240 × 155` volume.

---

## Framework Architecture

**Overall QA-CNN architecture**
*A `4 × 128³` MRI patch passes through four residual 3D encoder stages with channel attention to an `8³ × 512` bottleneck. Its pooled 512-D vector feeds a classical MLP and a 6-qubit variational circuit in parallel. Their outputs are fused into `h_attn`, which modulates the bottleneck channel-wise. A 3D decoder with skip connections from the encoder at `64³`, `32³` and `16³` then restores the full resolution.*
<p align="center">
  <img src="assets/architecture.png" width="100%" />
</p>

**Variational quantum circuit**
*Angle encoding `R_Y(πx_i)`, two variational layers of `Rot(θ, φ, λ)` rotations with a CNOT entangling chain, and Pauli-Z measurement on all six qubits over 100 shots. The output is averaged with that of a second copy of the circuit, in which small random rotations are inserted before measurement.*
<p align="center">
  <img src="assets/quantum_circuit.png" width="100%" />
</p>

**Balanced hybrid fusion and channel-wise modulation**
*The classical and quantum vectors are expanded to 512-D, scored by attention gates, balanced (`norm_c + norm_q = 1`), concatenated and fused into `h_attn`. This vector is broadcast over the `8 × 8 × 8` bottleneck and multiplied with it before decoding.*
<p align="center">
  <img src="assets/balanced_fusion.png" width="100%" />
</p>

**Progressive 3D decoder**
*Four stages restore the resolution from `8³` to `128³`. Each stage upsamples ×2 with a transposed convolution, group normalization and ReLU, and refines the result with a 3D convolution. Stages 1–3 first concatenate the encoder feature map of the same resolution. A `1×1×1` convolution produces the four-class map.*
<p align="center">
  <img src="assets/decoder.png" width="100%" />
</p>

---

## Getting Started

### Prerequisites

* Python 3.9+
* PyTorch 2.0.1+ (a CUDA GPU is recommended)
* PennyLane 0.32+

```bash
pip install -r requirements.txt
```

### Dataset

This work uses the **BraTS 2021** dataset (Task 1, segmentation):

* Challenge page: <https://www.med.upenn.edu/cbica/brats2021/>
* Download (Synapse, registration required): <https://www.synapse.org/#!Synapse:syn25829067>

Labels: `0` background, `1` necrotic / non-enhancing tumour core, `2` peritumoral edema, `4` enhancing tumour.

Convert the downloaded cases into the training format:
```bash
python scripts/preprocess_brats.py --brats_dir /path/to/BraTS2021_Training_Data \
                                   --output_dir ./preprocessed_data
```

### Training

```bash
python train.py --data_dir ./preprocessed_data \
                --output_dir ./runs/qacnn \
                --epochs 50 \
                --lr 1e-4
```

**Parameters:**
* `--data_dir`: Folder with the preprocessed `chunk_*.npz` files.
* `--output_dir`: Where `best.pt`, `last.pt` and `history.json` are saved.
* `--epochs`: Number of training epochs (default: `50`).
* `--lr`: Adam learning rate (default: `1e-4`).
* `--batch_size` / `--accumulation_steps`: Batch size and gradient accumulation (default: `1` / `4`).
* `--patch_size` / `--stride`: Sub-volume size and sliding-window stride (default: `128` / `64`).
* `--val_ratio` / `--test_ratio`: Subject-level split ratios (default: `0.1` / `0.1`).
* `--early_stopping`: Early-stopping patience in epochs (default: `3`).
* `--resume`: Path to a checkpoint to resume training from.

### Evaluation

```bash
python eval.py --checkpoint ./runs/qacnn/best.pt \
               --data_dir ./preprocessed_data
```

Reports Dice and HD95 for the Whole Tumour (WT), Tumour Core (TC) and Enhancing Tumour (ET) regions.

**Parameters:**
* `--checkpoint`: Path to the trained model.
* `--data_dir`: Folder with the preprocessed chunks (the held-out test split is used).
* `--overlap`: Sliding-window overlap (default: `0.75`).
* `--output_dir`: Optional folder for per-case metrics and, with `--save_figures`, overlay images.

### Inference

```bash
python predict.py --checkpoint ./runs/qacnn/best.pt \
                  --case_dir /path/to/BraTS2021_00000
```

Saves the predicted segmentation as a NIfTI file.

---

## License

This project is released under the MIT License. See the `LICENSE` file for details.
