"""Scenario 5: Full fine-tuning on real and synthetic data.

Proposal scenario 5: synthetic data mixed into full fine-tuning.
"""
from pipelines.runner import Scenario, main

SCENARIO = Scenario(
    name="finetune_real_synth",
    label="5",
    description="Full fine-tuning on real and synthetic data",
    main="finetune", main_data=("real", "synthetic"),
)

if __name__ == "__main__":
    main(SCENARIO)
