"""Control 8C: as finetune_real__helper_synth, with the helper trained on augmented real images.

The same question as linear_real__helper_aug, with full fine-tuning. Reuses the fine-tuned main model of finetune_real (same seed and settings) if it was saved. Needs data/augmented (python -m pipelines.data.make_augmented).
"""
from pipelines.runner import Scenario, main

SCENARIO = Scenario(
    name="finetune_real__helper_aug",
    label="8C",
    description="Control 8C: as finetune_real__helper_synth, with the helper trained on augmented real images",
    main="finetune", main_data=("real",), helper_data=("synthetic",), synthetic_set="augmented",
    controls=('finetune_real__helper_synth',),
)

if __name__ == "__main__":
    main(SCENARIO)
