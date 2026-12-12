"""One script per scenario. Names read as <main model>_<its data>[__helper_<helper data>]:

main model: zeroshot (no training), linear (frozen backbone, final layer trained),
            finetune (full fine-tuning)
data:       real (the 16 real images per class), synth (DataDream images),
            aug (augmented real images), extrareal (more real images per class, from extend_real.py);
            several joined with _ are mixed in one batch (e.g. real_aug_synth)
helper:     __helper_<data> adds the MLP helper, trained on that data

Each SCENARIO also has a label: 1-8 for the proposal's scenarios, and for controls
the label used in documents/experiment_design.md (e.g. 3C = control for scenario 3).
"""
