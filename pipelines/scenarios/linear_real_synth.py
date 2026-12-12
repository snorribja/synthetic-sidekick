"""Scenario 2: Frozen backbone, final layer trained on real and synthetic data.

Proposal scenario 2: synthetic data mixed into final-layer training.
"""
from pipelines.runner import Scenario, main

SCENARIO = Scenario(
    name="linear_real_synth",
    label="2",
    description="Frozen backbone, final layer trained on real and synthetic data",
    main="linear", main_data=("real", "synthetic"),
)

if __name__ == "__main__":
    main(SCENARIO)
