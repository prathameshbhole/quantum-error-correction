# Quantum Error Correction

Tutorial notebooks that build quantum error correction from the basics, with short theory and tested code.

## Notebooks (v0.3)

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

## Roadmap

- v0.4: biased noise
- v0.5: qLDPC codes and modern decoders
- v1.0: logical operations

## References

- P. W. Shor, Phys. Rev. A 52, R2493 (1995).
- A. M. Steane, Phys. Rev. Lett. 77, 793 (1996).
- D. Gottesman, arXiv:quant-ph/9705052.
- C. Gidney, Quantum 5, 497 (2021).
- N. Delfosse and N. H. Nickerson, Quantum 5, 595 (2021).
- M. A. Nielsen and I. L. Chuang, *Quantum Computation and Quantum Information*, ch. 8 and 10.

## License

MIT
