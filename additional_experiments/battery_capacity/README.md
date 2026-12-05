# Battery capacity and energy dynamics (reconstruction)
The original sensitivity driver was not found. This reconstruction uses the unchanged resource model and the original 120 world seeds, with battery capacities 120, 240, 480 and 1,000,000 (nonbinding). All 240 policy/world pairs at capacity 120 match archived imperfect and perfect-information utilities. Energy decomposition is instrumented at capacity 120 for the no-margin stable policy; it reproduces the reported travel expenditures and relocation counts, and second-half deferral rates. The first-three-below-five field uses zero-based steps (0–79), 80 if never; the severe-shift median is 20.5 (approximately step 21). No new parameter fitting. Run from repository root:

```bash
python additional_experiments/battery_capacity/reproduce_battery_sensitivity.py
```

The default output is a separate `generated` folder. Included CSVs are reconstructed outputs, not the lost original sensitivity archive.
