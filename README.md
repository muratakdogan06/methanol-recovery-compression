# Recovery effects on product-based compression comparisons

Calculation files supporting **Beyond Reactor Accuracy: Recovery Effects on Product-Based Compression Comparisons in CO₂-to-Methanol Synthesis**, by Murat Akdoğan.

Only calculations used or explicitly documented in the manuscript and Supporting Information are included. No manuscript drafts, cover letters, reviewer lists, literature PDFs, exploratory regression outputs, or superseded analyses are included.

## Contents

- `reproducibility/`: the numerical entry point, its required relative code tree, fixed inputs and properties, and direct dependency versions.
- `supporting_data/`: values underlying the manuscript and SI results, tables, figures, and declared sensitivity cases. Failed product screens remain included.
- `verification/`: archived independent numerical checks and the previously executed replay report.
- `FILE_INDEX.csv`: the manuscript/SI location and purpose of every selected file, with its SHA-256 hash.

Figure image files are not included. Numerical values underlying Figures 1–3 and S2 are retained as CSV files in `supporting_data/`. Figure S1 data are in `supporting_data/stationary_residuals128.csv`, Figure S3 data in `supporting_data/flash_pressure_contrasts24.csv`, and Figure S4 data in `supporting_data/supply_pressure_curves1212.csv`.

## Numerical replay

The archived calculations used Python 3.13.1. Install the direct dependencies in `reproducibility/requirements.txt` in an appropriate environment, then run:

```sh
cd reproducibility
python replay.py
```

Keep the relative numerical directories intact. Their historical date-based names are import paths, not additional analysis blocks.

The entry point checks 128 stationary prediction rows, re-solves 16 matched state/model combinations with two CSTR formulations, recalculates 96 nominal product outputs, and checks 32 factorization identities. For the flash-pressure and source-transfer blocks, it checks archived screen counts; it does not re-solve their complete phase blocks. The alternative H₂-calibration outputs are provided as archived results and are not recalculated by this entry point. Numerical verification is not experimental validation.

The publication selection was checked for file completeness, hash integrity, and reported output counts. The report in `verification/archived_replay_report.json` records an earlier executed replay; preparation of this selection did not run a new numerical replay or alter the scientific calculations. Local directory prefixes in verification-log metadata were replaced with `<original-project>/`; numerical values and code were unchanged.

## Evidence scope and source attribution

The primary reactor comparison uses 32 published observations; the four pressure pairs reuse eight of them. The source-transfer assessment uses 12 separate-source observations. Calculation and sensitivity counts do not denote additional experiments.

Original experimental measurements remain attributed to the cited publications and data repositories. The primary source is Seidel et al. (https://doi.org/10.1016/j.ces.2017.09.043); the source-transfer dataset and thesis are https://doi.org/10.14279/depositonce-26843 and https://doi.org/10.14279/depositonce-26824. Calibration and evaluation row roles are recorded in `reproducibility/separation_calibration_2026_11_10/01_roles_inputs21.csv`.

Some shared modules contain historical functions that are not invoked by the stated replay. Their presence does not extend the article's product or energy boundary. No new kinetic fitting or nitrogen-dose adjustment is performed.
