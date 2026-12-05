# Reconstructed original sensitivity analyses

The original standalone drivers and random seeds were not recovered. This reconstruction uses the archived original model and a documented, non-fitted seed choice. The results supersede the corresponding legacy sensitivity numbers only if the authors adopt the separately supplied manuscript revision.

Run from the repository root:

```bash
python additional_experiments/original_sensitivities/reproduce_sensitivities.py
```

Outputs default to `generated/original_sensitivities/`; `archived/` contains the tested reconstruction. Randomized solver tie-breaking uses the 360 original worlds and independent `SeedSequence([world_seed, 20261205])` streams, reset for each penalty to match perturbations. A uniform draw on [0, 0.001) is added to each eligible pair each step; all pair positions are drawn before masking. The contrast is penalty 1.4 minus zero, with margin zero and bonus 10. Reported results use equal scenario weighting, not pooled world weighting. All 720 default-solver records match the original factorial archive across all five metrics.

Common random numbers reuse the 30 original low-noise world seeds (`20261025 + 1400000 + rep`, rep 0–29) across all four scenarios. The underlying capability trajectories and Gaussian innovations are shared; noise scale and bias vary. The matched perfect-information values are identical within each world and policy across scenarios. The high-minus-low gap contrast uses 1,000 paired percentile bootstrap resamples, seed 20261206. The margin effect reverses under severe pessimistic shift relative to the main resource experiment; do not claim its direction is universally preserved.

Both reconstructions were executed twice; all six CSV outputs matched byte-for-byte in the tested environment. See `verification.log` and `../../docs/revision_audit_status.md`. The original historical sensitivity values are not claimed to have been reproduced exactly.
