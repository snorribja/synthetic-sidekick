# Seed check (2026-12-16, GCP VM, L4, code at `8f39610`)

`STEPS=seedcheck STOP_VM=1 bash next_runs.sh`: 50 DataDream images per species generated with a
different seed per species (class k: seed 1 + k; everything else as the original set; 11,514 s on the
L4), against images 0-49 of the original set (one seed for all species). `seed_check/`:

- `seed_check_images.csv`: seed structure, diversity, fidelity, species pairs, d_A per set
- `seed_check_runs.csv`, `seed_check_summary.csv`, `seed_check_tests.csv`: probes (S, 2, 3 and
  scenario 1) per seed, and new - old paired by seed
- `generate_seedperclass.json`: generation time; `seedcheck.log`: the full log

The mushroom/background views (`--views`) failed: the VM has no internet access, so CLIPSeg
could not be downloaded. The new set's record is in `data/synthetic_seedperclass/`; its images
are on the VM's disk.
