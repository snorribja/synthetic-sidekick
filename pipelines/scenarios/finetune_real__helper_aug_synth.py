"""Control 8CS: as finetune_real__helper_aug (8C), with DataDream images added to the helper's data.

The 3CS question with full fine-tuning: compare with 8C. Reuses the fine-tuned main model of
finetune_real (same seed and settings) if it was saved. Needs data/augmented (python -m pipelines.data.make_augmented).
"""
from pipelines.runner import Scenario, main

SCENARIO = Scenario(
    name="finetune_real__helper_aug_synth",
    label="8CS",
    description="Full fine-tuning on real data, helper trained on augmented and synthetic data",
    main="finetune", main_data=("real",), helper_data=("augmented", "synthetic"),
    controls=("finetune_real__helper_aug",),
)

if __name__ == "__main__":
    main(SCENARIO)
