# Quantum Error Correction

Tutorial notebooks that build quantum error correction from the basics, with short theory and tested code.

## Notebooks (v0.1)

| Notebook | Topic |
|---|---|
| [01](notebooks/01_noise_channels.ipynb) | Pauli noise channels and fidelity |
| [02](notebooks/02_repetition_codes.ipynb) | Bit-flip and phase-flip repetition codes |
| [03](notebooks/03_shor_code.ipynb) | Shor [[9,1,3]] code |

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

All results use independent (code-capacity) noise with perfect syndrome measurement.
These are not fault-tolerance thresholds. Circuit-level noise comes in a later release.

## Roadmap

- v0.2: stabilizer and CSS codes
- v0.3: circuit-level noise and surface code
- v0.4: biased noise
- v0.5: qLDPC codes and modern decoders
- v1.0: logical operations

## References

- P. W. Shor, Phys. Rev. A 52, R2493 (1995).
- A. M. Steane, Phys. Rev. Lett. 77, 793 (1996).
- M. A. Nielsen and I. L. Chuang, *Quantum Computation and Quantum Information*, ch. 8 and 10.

## License

MIT
