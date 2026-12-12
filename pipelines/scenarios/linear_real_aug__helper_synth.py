"""Control 3AS: as 2A (real + augmented in the final layer), plus a helper on DataDream images.

The helper version of 2AS: with augmentation already in the main model, is a synthetic
helper still worth adding? Compare with 2A and 2AS.
"""
from pipelines.runner import Scenario, main

SCENARIO = Scenario(
    name="linear_real_aug__helper_synth",
    label="3AS",
    description="Frozen backbone, final layer on real + augmented data, helper on synthetic data",
    main="linear", main_data=("real", "augmented"), helper_data=("synthetic",),
    controls=("linear_real_aug", "linear_real_aug_synth"),
)

if __name__ == "__main__":
    main(SCENARIO)
