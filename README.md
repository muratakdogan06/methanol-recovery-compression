# Beyond reactor accuracy: recovery effects on product-based compression comparisons

Calculation files supporting **Beyond Reactor Accuracy: Recovery Effects on Product-Based Compression Comparisons in CO₂-to-Methanol Synthesis**, by Murat Akdoğan.



## Contents

- `reproducibility/`: the numerical entry point, its required relative code tree, fixed inputs and properties, and direct dependency versions.
- `supporting_data/`: values underlying the manuscript and SI results, tables, figures, and declared sensitivity cases. 
- `verification/`: archived independent numerical checks and the previously executed replay report.
- `FILE_INDEX.csv`: the manuscript/SI location and purpose of every selected file, with its SHA-256 hash.


## Numerical replay

The archived calculations used Python 3.13.1. Install the direct dependencies in `reproducibility/requirements.txt` in an appropriate environment, then run:

```sh
cd reproducibility
python replay.py
```


## Evidence scope and source attribution

The primary reactor comparison uses 32 published observations; the four pressure pairs reuse eight of them. The source-transfer assessment uses 12 separate-source observations. Calculation and sensitivity counts do not denote additional experiments.

Original experimental measurements remain attributed to the cited publications and data repositories. The primary source is Seidel et al. (https://doi.org/10.1016/j.ces.2017.09.043); the source-transfer dataset and thesis are https://doi.org/10.14279/depositonce-26843 and https://doi.org/10.14279/depositonce-26824. Calibration and evaluation row roles are recorded in `reproducibility/separation_calibration_2026_11_10/01_roles_inputs21.csv`.


## Citation

If you use this repository, please cite:

**Manuscript:** Akdoğan, M. *Beyond Reactor Accuracy: Recovery Effects on Product-Based Compression Comparisons in CO₂-to-Methanol Synthesis.* Energy & Fuels (submitted, 2026).
