"""Variational quantum circuit used in the QA-CNN bottleneck.

The circuit has four phases:

1. **Angle encoding**: each input feature ``x_i`` in ``[0, 1]`` is loaded with
   ``RY(pi * x_i)``.
2. **Variational layers**: a general rotation ``RZ(lambda) RY(phi) RZ(theta)``
   on every qubit, followed by a chain of CNOTs between neighbouring qubits.
3. **Perturbation** (perturbed copy only): ``RX(alpha) RY(beta) RZ(gamma)`` with
   angles drawn from ``U(-pi/6, pi/6)``.
4. **Measurement**: Pauli-Z on every qubit, averaged over the shots.

With 6 qubits and 2 layers the circuit has 52 gates and 36 trainable parameters.
"""

import math
from typing import Optional

import pennylane as qml
import torch
import torch.nn as nn

N_QUBITS = 6
N_LAYERS = 2
N_SHOTS = 100
MAX_PERTURBATION = math.pi / 6


def build_quantum_circuit(
    n_qubits: int = N_QUBITS,
    n_layers: int = N_LAYERS,
    shots: int = N_SHOTS,
    device_name: str = "default.qubit",
):
    """Create the QNode, differentiated with the parameter-shift rule.

    The QNode takes ``inputs`` of shape ``(n_qubits,)``, ``weights`` of shape
    ``(n_layers, n_qubits, 3)`` and optional ``perturbation`` angles of shape
    ``(n_qubits, 3)``.
    """
    dev = qml.device(device_name, wires=n_qubits, shots=shots)

    @qml.qnode(dev, interface="torch", diff_method="parameter-shift")
    def circuit(inputs, weights, perturbation=None):
        for i in range(n_qubits):
            qml.RY(math.pi * inputs[i], wires=i)

        for layer in range(n_layers):
            for i in range(n_qubits):
                qml.RZ(weights[layer, i, 0], wires=i)
                qml.RY(weights[layer, i, 1], wires=i)
                qml.RZ(weights[layer, i, 2], wires=i)
            for i in range(n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])

        if perturbation is not None:
            for i in range(n_qubits):
                qml.RZ(perturbation[i, 2], wires=i)
                qml.RY(perturbation[i, 1], wires=i)
                qml.RX(perturbation[i, 0], wires=i)

        return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

    return circuit


class QuantumLayer(nn.Module):
    """Quantum branch: average of the original and the perturbed circuit outputs.

    Maps a ``(batch, n_qubits)`` tensor with values in ``[0, 1]`` to a
    ``(batch, n_qubits)`` tensor of Pauli-Z averages. The circuit is simulated
    on the CPU.
    """

    def __init__(self, n_qubits: int = N_QUBITS, n_layers: int = N_LAYERS, shots: int = N_SHOTS):
        super().__init__()
        self.n_qubits = n_qubits
        self.circuit = build_quantum_circuit(n_qubits, n_layers, shots)
        self.weights = nn.Parameter(2 * math.pi * torch.rand(n_layers, n_qubits, 3))

    def _run(self, x: torch.Tensor, weights: torch.Tensor, perturbation: Optional[torch.Tensor] = None):
        return torch.stack(list(self.circuit(x, weights, perturbation)))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        weights = self.weights.cpu()
        outputs = []
        for x in inputs.cpu():
            perturbation = torch.empty(self.n_qubits, 3).uniform_(-MAX_PERTURBATION, MAX_PERTURBATION)
            outputs.append(0.5 * (self._run(x, weights) + self._run(x, weights, perturbation)))
        return torch.stack(outputs).to(inputs)
