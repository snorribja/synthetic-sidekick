"""Control 2AS: as 2A (real + augmented mixed into final-layer training), plus DataDream images.

Augmentation is free and beat the synthetic images in the first runs; this asks whether
synthetic images still add anything once the real images are already augmented.
Compare with 2A.
"""
from pipelines.runner import Scenario, main

SCENARIO = Scenario(
    name="linear_real_aug_synth",
    label="2AS",
    description="Frozen backbone, final layer trained on real, augmented and synthetic data mixed",
    main="linear", main_data=("real", "augmented", "synthetic"),
    controls=("linear_real_aug",),
)

if __name__ == "__main__":
    main(SCENARIO)
