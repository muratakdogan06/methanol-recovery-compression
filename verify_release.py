"""Verify SHA-256 checksums and core numerical invariants of archived outputs."""
from pathlib import Path
import hashlib
import json
import pandas as pd

ROOT = Path(__file__).resolve().parent
manifest = json.loads((ROOT / "SHA256SUMS.json").read_text())

for rel, expected in manifest.items():
    actual = hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()
    assert actual == expected, f"SHA-256 mismatch: {rel}"

qa = json.loads((ROOT / "outputs/step4_qa_summary.json").read_text())
assert qa["max_dual_solver_diff_mol_s"] < 1e-12
assert qa["max_atom_relative_error"] < 1e-12

p4 = pd.read_csv(ROOT / "outputs/step4_paired_metrics_4models.csv")
assert len(p4[p4["dataset"] == "Seidel"]) == 16 * 4 * 2
assert len(p4[p4["dataset"] == "TUBerlin"]) == 6 * 4 * 2

vle = pd.read_csv(ROOT / "outputs/step5_vle_perturbation.csv")
assert vle["vle_scenario"].nunique() == 8

rec_st = pd.read_csv(ROOT / "outputs/step6_recycle_states.csv")
assert len(rec_st) == 384
assert rec_st["carbon_closure_err"].max() < 1e-12

pfr_st = pd.read_csv(ROOT / "outputs/step6b_pfr_recycle_states.csv")
assert len(pfr_st) == 64

print(json.dumps({
    "status": "PASS",
    "verified_files_sha256": len(manifest),
    "max_dual_solver_diff_mol_s": qa["max_dual_solver_diff_mol_s"],
    "max_atom_relative_error": qa["max_atom_relative_error"],
    "cstr_recycle_states": len(rec_st),
    "pfr_recycle_states": len(pfr_st),
}, indent=2))
