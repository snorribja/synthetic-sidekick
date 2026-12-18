"""Control 5A: as finetune_real_synth, with augmented real images in place of synthetic.

The same question as linear_real_aug, with full fine-tuning. Needs data/augmented (python -m pipelines.data.make_augmented).
"""
from pipelines.runner import Scenario, main

SCENARIO = Scenario(
    name="finetune_real_aug",
    label="5A",
    description="Control 5A: as finetune_real_synth, with augmented real images in place of synthetic",
    main="finetune", main_data=("real", "synthetic"), synthetic_set="augmented",
    controls=('finetune_real_synth',),
)

if __name__ == "__main__":
    main(SCENARIO)
