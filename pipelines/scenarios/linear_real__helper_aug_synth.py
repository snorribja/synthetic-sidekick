"""Control 3CS: as linear_real__helper_aug (3C), with DataDream images added to the helper's data.

Each helper step sees 32 augmented and 32 synthetic images. Asks the 2AS question for a helper:
do synthetic images add anything once the helper already has augmented copies of the real photos?
Compare with 3C. Needs data/augmented (python -m pipelines.data.make_augmented).
"""
from pipelines.runner import Scenario, main

SCENARIO = Scenario(
    name="linear_real__helper_aug_synth",
    label="3CS",
    description="Frozen backbone, final layer trained on real data, helper trained on augmented and synthetic data",
    main="linear", main_data=("real",), helper_data=("augmented", "synthetic"),
    controls=("linear_real__helper_aug",),
)

if __name__ == "__main__":
    main(SCENARIO)
