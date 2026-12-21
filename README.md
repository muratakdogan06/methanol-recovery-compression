# Decoupling Reactor Kinetic Accuracy from Compression-Energy Decisions in CO2-to-Methanol Processes via High-Pressure Flash Elasticity

Computational reproducibility archive supporting the study by Murat Akdoğan (Department of Chemical Engineering, Hacettepe University, Ankara, Türkiye).

## Repository Contents
- `src/`: Python modeling scripts for isothermal CSTR and 1D PFR reactor balances, four commercial Cu/ZnO/Al2O3 kinetic formulations (VBF 1996, Nestler-SRK 2020, Slotboom 2020 6p, van Schagen 2025 7p), physical separation and eight-scenario VLE sensitivity, analytical dew-point elasticity decomposition, closed recycle-loop scale-up, and figure-generation code.
- `parameters/`: Fixed thermodynamic property inputs and calibrated phase-equilibrium parameter JSON files.
- `outputs/`: Archived CSV and JSON numerical results across all experimental pressure pairs, VLE perturbation scenarios, elasticity decompositions, and closed CSTR/PFR recycle-loop matrices.
- `SHA256SUMS.json` and `verify_release.py`: SHA-256 verification manifest and integrity check script.

## Experimental Data
Experimental observations were obtained from the cited primary publications and publicly accessible data repositories (Seidel et al., 2018; Javed et al., 2026) and are not redistributed in this archive.

## Quick Verification
```bash
pip install -r requirements.txt
python3 verify_release.py
```
