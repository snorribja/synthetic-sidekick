"""Control 5AS: as 5A (real + augmented mixed into full fine-tuning), plus DataDream images.

5A was the best pipeline in the first runs; this asks whether synthetic images add
anything on top of it. Compare with 5A.
"""
from pipelines.runner import Scenario, main

SCENARIO = Scenario(
    name="finetune_real_aug_synth",
    label="5AS",
    description="Full fine-tuning on real, augmented and synthetic data mixed",
    main="finetune", main_data=("real", "augmented", "synthetic"),
    controls=("finetune_real_aug",),
)

if __name__ == "__main__":
    main(SCENARIO)
