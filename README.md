# Decision Reliability in Multi-UAV Task Allocation under Imperfect Capability Estimation

**Version:** 1.1.0-rc2 release candidate — revised manuscript reproducibility package; publication/tag/DOI not yet confirmed.

Reproducibility materials for a simulation-based manuscript. The data are **synthetic**; no physical UAV flight experiments or measured battery discharge curves are included.

## Repository structure

| Path | Purpose |
|---|---|
| `experiments/01_initial_factorial.py` | Seven scenarios, eight policy combinations, 2,880 evaluations; initial allocation and factorial effects |
| `experiments/02_decision_reliability_audit.py` | Decision-level eligibility errors and missed feasible tasks, 2,880 evaluations |
| `experiments/03_initial_matched_oracle.py` | Supplementary initial-simulator matched-oracle audit, 1,440 evaluations |
| `experiments/04_resource_constrained.py` | Persistent battery and position states, 120 worlds, three policies, 360 evaluations, policy-matched perfect-information comparator |
| `notebooks/` | Equivalent cleaned Jupyter notebooks |
| `results/` | Archived generated outputs, one ZIP per experiment |
| `configs/seeds.json` | Base seed, scenario/world offsets, and bootstrap seeds |
| `docs/manuscript_numeric_audit.csv` | Comparison of 162 manuscript table values with rerun outputs |
| `docs/AUDIT_STATUS.json` | Scope and limitations of the independent CLI audit |

**Important:** Experiment 03's initial-simulator oracle is not the resource-constrained perfect-information comparator in Experiment 04. The initial oracle is an idealized per-step reference; Experiment 04 allows policy-dependent battery and position trajectories.

## Install

Use Python 3.13.5 (the verified local version) in an isolated environment. These pinned package versions reflect the local audit environment; a fresh-environment installation has **not** been independently validated.

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Reproduce the experiments

Run from the repository root, in this order:

```bash
python experiments/01_initial_factorial.py
python experiments/02_decision_reliability_audit.py
python experiments/03_initial_matched_oracle.py
python experiments/04_resource_constrained.py
python scripts/check_results.py
```

Scripts write to their own `*_Results/` folders in the current working directory (or `/content/` when running in Colab). Results ZIP archives are provided for comparison. Run times may be significant for the bootstrap analyses.

## Seed and scenario identifiers

The base seed is `20261025`. See `configs/seeds.json` for formulas and offsets; scenario iteration order must be preserved. The negative-bias scenario with bias -13 was renamed from `shift_overconfidence` to `moderate_pessimistic_shift` without changing parameters or scenario order. The severe-bias scenario retains the code identifier `severe_shift`, displayed as *Severe pessimistic shift* in the manuscript.

## Validation evidence and limitations

- Four extracted experiment scripts completed in local reruns.
- All 12 CSV files from experiments 01–03 matched earlier output numerically after scenario-label normalization.
- Resource-constrained experiment generated 360 policy-evaluation records.
- A separate table-level audit found 162/162 displayed values in manuscript Tables 4–8 consistent with rerun outputs after two-decimal rounding.
- **Not yet independently verified:** fresh-environment installation, all figure confidence-interval coordinates, and external reproducibility on another operating system.

The results do not establish operational UAV safety, physical energy consumption, or performance guarantees outside the synthetic model.

## Additional controlled experiments

The internal directory numbers are retained for reproducibility; the manuscript uses descriptive experiment names. All original files and numerical results are retained (except updated release metadata).

| Directory under `additional_experiments/` | Experiment | Archived rows |
|---|---|---:|
| `Revision_E05` | Controlled tie-breaking and score attribution (preliminary) | 840 |
| `Revision_Audit` | Extended tie-breaking comparison used in manuscript | 3,360 |
| `Revision_E06` | Temporal correlation and explicit estimation filtering | 2,160 |
| `Revision_E07` | Symmetric bias and uncertainty reporting | 5,400 |
| `Revision_E08` | Travel-energy sensitivity | 6,720 |
| `Revision_E09` | Spatial robustness | 3,840 |
| `Revision_E10` | Resource feedback under temporally correlated errors | 8,640 |
| `Revision_E11` | Scalability and heterogeneous UAV–task configurations | 17,280 |

Each directory contains the original experiment script, archived CSV results and dependent source definitions. Seed formulas are in the scripts; experiment-specific README files describe conditions and limitations. The CSV counts denote records, not necessarily unique simulated trajectories. In particular the extended tie-breaking comparison stores paired contrasts, and scalability timing is separately archived (14,400 timed decisions).

```bash
python scripts/check_additional_results.py
python scripts/reproduce_additional.py --output generated/additional_experiments
# Or run selected experiments in a fresh destination:
python scripts/reproduce_additional.py --experiments 6 7 --output generated/temporal_bias
```

Use Linux or a compatible Python environment (e.g. WSL); the original parallel scripts use process pools, and the spatial experiment dynamically loads a sibling module. Fresh cross-platform execution has not been validated. The runner copies the entire archive into a new directory before executing selected scripts; unselected outputs remain archived copies. The runner verifies newly generated non-timing CSVs against their archived counterparts to numerical tolerance. Timing varies by hardware and is not expected to match exactly.

## Battery-capacity and energy analysis

```bash
python additional_experiments/battery_capacity/reproduce_battery_sensitivity.py
```

See `additional_experiments/battery_capacity/README.md` for the reconstruction scope.

## Original sensitivity reconstructions

```bash
python additional_experiments/original_sensitivities/reproduce_sensitivities.py
```

The reconstructed randomized tie-breaking and common-random-number analyses provide 1,440 and 360 records, respectively. See `additional_experiments/original_sensitivities/README.md` for seed choices, numerical differences, and verification scope. Both reruns produced identical CSVs; the 720 default-solver records also agree with the original factorial archive. These are transparent reconstructions, not recovered original drivers.

## Figure reproduction

```bash
python figure_reproduction/initial_results/reproduce_figures.py
python figure_reproduction/margin_sweep/reproduce_margin_sweep.py
python figure_reproduction/policy_mechanisms/reproduce_figures.py
python figure_reproduction/resource_and_scalability/reproduce_figures.py
```

The first two scripts read the original archived results or original simulation definitions. The remaining scripts reproduce plots from included CSV snapshots; notebooks are also supplied. The margin sweep reproduces 42 means and checks the 14 conditions shared with the factorial archive. Archived plots are included for reference; the Python drivers write regenerated plots under `generated/`. The notebook versions write to their working directory. Original notebooks and archived results remain available.

## Verification scope

`docs/initial_release/` preserves the previous release manifest and checksums (historical, not the current inventory). `SHA256SUMS.txt` and `MANIFEST.json` describe the updated package. Archived audits check group means, paired contrasts and selected invariants; the temporal-resource and scalability audit also recomputes bootstrap endpoints. These are not independent fresh simulation reruns. The margin sweep and battery-capacity/energy analysis are included as reconstructions using the original simulation code and seeds. The battery reconstruction matches all 240 baseline policy/world utility pairs and the main energy results. The original randomized tie-breaking and common-random-number sensitivity drivers remain unavailable; documented reconstructions are now included and rerun successfully. Their numerical results differ from the legacy manuscript values, so the corresponding manuscript passages must be updated before publication. This package does not establish complete independent end-to-end reproduction of every manuscript result.

## Citation, license and release

See `CITATION.cff` and the unchanged MIT `LICENSE`. Confirm coauthor approval and the repository URL before release. Suggested tag: `v1.1.0` after verification; archive via Zenodo if desired. No DOI is claimed.
