"""QA-CNN: a hybrid quantum-classical 3D CNN for brain tumour segmentation."""

from typing import Sequence

import torch
import torch.nn as nn

from .blocks import DecoderBlock3D, EncoderBlock3D
from .fusion import BalancedHybridFusion
from .quantum_circuit import N_LAYERS, N_QUBITS, build_quantum_layer

# BraTS labels are {0, 1, 2, 4}. The network predicts 5 channels so that the
# channel index equals the label value; channel 3 is never a target.
NUM_CLASSES = 5
BRATS_LABELS = (0, 1, 2, 4)
TUMOR_LABELS = (1, 2, 4)


class QACNN(nn.Module):
    """Quantum-Assisted CNN.

    Pipeline for an input patch ``(B, 4, 128, 128, 128)``:

    1. **3D encoder**: four ``EncoderBlock3D`` stages (64, 128, 256, 512
       channels) reduce the patch to an ``8^3 x 512`` bottleneck ``B``.
    2. **Parallel bottleneck**: global average pooling gives a 512-D latent
       vector, which feeds both
       a classical MLP (512 -> 64 -> 6) and
       a quantum branch (MLP 512 -> 64 -> 6, then a 6-qubit, 2-layer VQC).
    3. **Balanced hybrid fusion**: the two 6-D vectors are fused into a 512-D
       attention vector ``h_attn``.
    4. **Channel-wise modulation**: ``B' = B * h_attn``, broadcast over space.
    5. **3D decoder**: four ``DecoderBlock3D`` stages with skip connections
       restore the 128^3 resolution, and a 1x1x1 convolution produces the
       class logits.

    Args:
        in_channels: Number of MRI modalities.
        num_classes: Number of output channels (5: labels 0, 1, 2, 4 plus an
            unused channel 3).
        encoder_channels: Channel width of the four encoder stages. The last
            entry is the bottleneck width and the size of ``h_attn``.
        n_qubits: Qubits in the variational circuit (also the width of the
            classical and quantum bottleneck projections).
        n_layers: Variational layers in the circuit.
    """

    def __init__(
        self,
        in_channels: int = 4,
        num_classes: int = NUM_CLASSES,
        encoder_channels: Sequence[int] = (64, 128, 256, 512),
        n_qubits: int = N_QUBITS,
        n_layers: int = N_LAYERS,
        projection_hidden: int = 64,
    ):
        super().__init__()
        if len(encoder_channels) != 4:
            raise ValueError("encoder_channels must list exactly four stage widths.")
        c1, c2, c3, c4 = encoder_channels

        # 3D encoder: 128^3 -> 64^3 -> 32^3 -> 16^3 -> 8^3
        self.e1 = EncoderBlock3D(in_channels, c1)
        self.e2 = EncoderBlock3D(c1, c2)
        self.e3 = EncoderBlock3D(c2, c3)
        self.e4 = EncoderBlock3D(c3, c4)

        # Parallel quantum-classical bottleneck
        self.gap = nn.AdaptiveAvgPool3d(1)
        self.mlp_c = nn.Sequential(nn.Linear(c4, projection_hidden), nn.ReLU(), nn.Linear(projection_hidden, n_qubits))
        self.mlp_q = nn.Sequential(nn.Linear(c4, projection_hidden), nn.ReLU(), nn.Linear(projection_hidden, n_qubits))
        self.qlayer = build_quantum_layer(n_qubits, n_layers)
        self.fusion = BalancedHybridFusion(in_features=n_qubits, fused_dim=c4)

        # 3D decoder: DecoderBlock3D(in, skip, out), 8^3 -> 16^3 -> ... -> 128^3
        self.d1 = DecoderBlock3D(c4, c4, c3)
        self.d2 = DecoderBlock3D(c3, c3, c2)
        self.d3 = DecoderBlock3D(c2, c2, c1)
        self.d4 = DecoderBlock3D(c1, c1, c1 // 2)
        self.out = nn.Conv3d(c1 // 2, num_classes, kernel_size=1)

    def quantum_features(self, latent: torch.Tensor) -> torch.Tensor:
        """Run the quantum branch in float32, even inside an autocast region."""
        with torch.autocast(device_type=latent.device.type, enabled=False):
            return self.qlayer(self.mlp_q(latent.float())).float()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Encode
        x1, s1 = self.e1(x)
        x2, s2 = self.e2(x1)
        x3, s3 = self.e3(x2)
        bottleneck, s4 = self.e4(x3)

        # Global latent vector of the bottleneck
        b, c = bottleneck.shape[:2]
        latent = self.gap(bottleneck).view(b, c)

        # Parallel classical and quantum projections, then balanced fusion
        h_classical = self.mlp_c(latent)
        h_quantum = self.quantum_features(latent)
        h_attn = self.fusion(h_classical.float(), h_quantum)

        # Channel-wise modulation of the spatial bottleneck
        bottleneck = bottleneck * h_attn.view(b, c, 1, 1, 1).to(bottleneck.dtype)

        # Decode
        y = self.d1(bottleneck, s4)
        y = self.d2(y, s3)
        y = self.d3(y, s2)
        y = self.d4(y, s1)
        return self.out(y)


def count_parameters(model: nn.Module) -> dict:
    """Trainable parameter counts for the whole model and its quantum layer."""
    total = sum(p.numel() for p in model.parameters() if p.requires_grad)
    quantum = sum(p.numel() for p in model.qlayer.parameters()) if hasattr(model, "qlayer") else 0
    return {"total": total, "quantum": quantum, "classical": total - quantum}
