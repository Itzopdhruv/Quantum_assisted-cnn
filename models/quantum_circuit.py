"""Variational quantum circuit used in the QA-CNN bottleneck.

The circuit has four phases:

1. **Angle encoding**: each of the ``n_qubits`` input features ``x_i`` is
   loaded with ``RY(pi * x_i)``.
2. **Variational layers** (``n_layers`` of them): an arbitrary single-qubit
   rotation ``RZ(lambda) RY(phi) RZ(theta)`` on every qubit, followed by a
   linear chain of CNOTs ``(q_0, q_1), ..., (q_{n-2}, q_{n-1})``.
3. Layer 2 repeats the rotations and the entangling chain with its own weights.
4. **Measurement**: the expectation value ``<Z_i>`` of every qubit, giving a
   real feature vector in ``[-1, 1]^{n_qubits}``.

With the default 6 qubits and 2 layers the circuit has
``2 x 6 x 3 = 36`` trainable parameters.
"""

import pennylane as qml
import torch

N_QUBITS = 6
N_LAYERS = 2


def build_quantum_circuit(n_qubits: int = N_QUBITS, n_layers: int = N_LAYERS, device_name: str = "default.qubit"):
    """Create the PennyLane QNode of the variational circuit.

    The QNode takes ``inputs`` of shape ``(..., n_qubits)`` and ``weights`` of
    shape ``(n_layers, n_qubits, 3)``.
    """
    dev = qml.device(device_name, wires=n_qubits)

    @qml.qnode(dev, interface="torch")
    def circuit(inputs, weights):
        # Phase 1: angle encoding.
        for i in range(n_qubits):
            qml.RY(inputs[..., i] * torch.pi, wires=i)

        # Phases 2-3: variational rotations and nearest-neighbour entanglement.
        for layer in range(n_layers):
            for i in range(n_qubits):
                qml.RZ(weights[layer, i, 0], wires=i)
                qml.RY(weights[layer, i, 1], wires=i)
                qml.RZ(weights[layer, i, 2], wires=i)
            for i in range(n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])

        # Phase 4: Pauli-Z read-out on every qubit.
        return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

    return circuit


def build_quantum_layer(n_qubits: int = N_QUBITS, n_layers: int = N_LAYERS, device_name: str = "default.qubit"):
    """Wrap the circuit as a ``torch.nn.Module``, so its weights train with the CNN.

    The layer maps a ``(batch, n_qubits)`` tensor to a ``(batch, n_qubits)``
    tensor of Pauli-Z expectation values. Its weights are stored under the
    parameter name ``weights``.
    """
    circuit = build_quantum_circuit(n_qubits, n_layers, device_name)
    return qml.qnn.TorchLayer(circuit, {"weights": (n_layers, n_qubits, 3)})
