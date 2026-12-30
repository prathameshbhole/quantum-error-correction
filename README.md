# Quantum Error Correction

Tutorial notebooks that build quantum error correction from the basics, with short theory and tested code.

## Notebooks (v1.1)

| Notebook | Topic |
|---|---|
| [01](notebooks/01_noise_channels.ipynb) | Pauli noise channels and fidelity |
| [02](notebooks/02_repetition_codes.ipynb) | Bit-flip and phase-flip repetition codes |
| [03](notebooks/03_shor_code.ipynb) | Shor [[9,1,3]] code |
| [04](notebooks/04_stabilizers.ipynb) | Stabilizers and Knill-Laflamme conditions |
| [05](notebooks/05_steane_code.ipynb) | Steane [[7,1,3]] code and transversal gates |
| [06](notebooks/06_five_qubit_code.ipynb) | Five-qubit code and code comparison |
| [07](notebooks/07_circuit_noise.ipynb) | Circuit-level noise and detectors |
| [08](notebooks/08_surface_code.ipynb) | Rotated surface code threshold |
| [09](notebooks/09_matching_union_find.ipynb) | Matching and union-find decoders |
| [10](notebooks/10_xzzx_surface_code.ipynb) | XZZX surface code under biased noise |
| [11](notebooks/11_cat_repetition.ipynb) | Cat qubits with a repetition code |
| [12](notebooks/12_ldpc_cat.ipynb) | LDPC-cat codes |
| [13](notebooks/13_qldpc_codes.ipynb) | Hypergraph product and gross code |
| [14](notebooks/14_bposd_relaybp.ipynb) | BP, BP+OSD and Relay-BP |
| [15](notebooks/15_color_codes.ipynb) | Color-code memory |
| [16](notebooks/16_surgery_magic_states.ipynb) | Lattice surgery and magic state distillation |
| [17](notebooks/17_neural_decoder.ipynb) | A small neural decoder |
| [18](notebooks/18_image_comparison.ipynb) | Quantum image encoding: comparing codes and decoders |

## Quick start

Python 3.12 was used for testing.

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest
jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb
```

To edit notebooks interactively, also install `jupyterlab`.

## Scope

Notebooks 01-06 use code-capacity noise with perfect syndrome measurement.
Notebooks 07-09 use a uniform circuit-level noise model; thresholds apply to that model only.

Notebook 10 uses biased code-capacity noise. Notebooks 11 and 12 use an effective Pauli model of cat qubits
with illustrative constants, not a bosonic simulation.

Notebooks 13 and 14 use code-capacity or phenomenological noise. Notebook 15 is circuit-level.

Notebook 18 uses code-capacity noise applied at the logical-qubit level.
Notebook 16 simulates lattice surgery without noise. Notebook 17 is circuit-level.

The repository is hardware-independent: no device calibration or native gate set is modelled.
Notebooks 11 and 12 are specific to cat qubits.

## Layout

- `src/qec/`: codes, noise models and decoders
- `notebooks/`: tutorials, saved with outputs
- `tests/`: checks for `src/qec`
- `results/`: plots written by the notebooks

## References

- P. W. Shor, Phys. Rev. A 52, R2493 (1995).
- A. M. Steane, Phys. Rev. Lett. 77, 793 (1996).
- D. Gottesman, arXiv:quant-ph/9705052.
- C. Gidney, Quantum 5, 497 (2021).
- N. Delfosse and N. H. Nickerson, Quantum 5, 595 (2021).
- S. Bravyi et al., Nature 627, 778 (2024).
- T. Muller et al., arXiv:2506.01779.
- C. Horsman et al., New J. Phys. 14, 123011 (2012).
- S. Bravyi and A. Kitaev, Phys. Rev. A 71, 022316 (2005).
- M. A. Nielsen and I. L. Chuang, *Quantum Computation and Quantum Information*, ch. 8 and 10.

## License

MIT
