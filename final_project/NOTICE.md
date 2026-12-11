# Attribution and modifications

Quantum circuit source: Tak Hur, Leeseok Kim, Daniel K. Park,
“Quantum convolutional neural network for classical data classification”,
Quantum Machine Intelligence 4, 3 (2022), arXiv:2108.00661.
Repository: https://github.com/takh04/QCNN
Pinned commit: 9091189e198cb9d50c5e938b224a17bcfb2c14f9

Upstream license: Apache License 2.0, retained verbatim as vendor/LICENSE.md.
Original unitary.py, QCNN_circuit.py and Training.py are retained unchanged in vendor/.
Exact downloaded file hashes and attribution: SOURCE.json.

Modified file circuit.py: extracted only conv_layer1/2/3, pooling_layer1/2/3,
and QCNN_structure without changing function bodies; replaced imports with
package-relative unitary import and removed unrelated embedding/dispatcher imports.
U_SO4 and Pooling_ansatz1 are executed directly from unchanged vendor/unitary.py.

New project code: models.py Torch adapters and two-output classical CNN;
data.py existing Quick Draw split selection; train.py CPU Adam training/validation;
test_final.py circuit-order and numerical compatibility tests.
No claim of authorship of the upstream circuit. No circuit redesign.
