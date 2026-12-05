# Revised repository verification

Prepared 2026-12-05 as release candidate 1.1.0. Original source snapshot commit `130f8e86fe1e75d76b865cf6a4db3e82272096a4`.

- All original payload files (scripts, notebooks, results, seed configuration, license, historical audit) are byte-identical to the supplied repository. Release metadata and ignore rules updated.
- All additional archived results checked; paired means recomputed for temporal correlation, symmetric bias, travel sensitivity and spatial robustness. Bootstrap endpoints independently recomputed for temporal-resource and scalability only. Extended tie-breaking checked against reported assignment-change counts.
- Temporal correlation experiment rerun from scratch in separate output tree; all three CSVs agree with archived values within 1e-12. Other added experiments were not rerun end-to-end in this packaging session.
- Four figure reproduction drivers executed successfully; archived figure inputs match corresponding simulation CSVs byte-for-byte. Margin sweep regenerated 42 means matching archived reconstruction, with all 14 common factorial conditions verified.
- Battery reconstruction matches all 240 baseline imperfect/perfect utility pairs, reproduces headline sweep and energy values.
- Environment: Python 3.13.5, NumPy 2.3.5, pandas 2.2.3, SciPy 1.17.0, Matplotlib 3.10.8, IPython 9.14.0. Fresh installation and other OS not tested.
- Manuscript check: the raw baseline at noise SD 22, rho=0 is 66.3763888889% (66.38% at two decimals), not 66.40% as written in the supplied latest manuscript. No manuscript file is changed in this package.
- Original randomized tie-breaking and common-random-number drivers remain missing, but documented reconstructions were executed twice, producing six byte-identical CSV files. All 720 default-solver records agree with the original archive. New randomized tie-breaking and common-random-number outputs differ from legacy manuscript values; adoption requires corresponding manuscript revisions. The direction of the margin effect reverses under severe pessimism in the shared-world reconstruction. No claim of full independent reproduction, public release, or DOI.
