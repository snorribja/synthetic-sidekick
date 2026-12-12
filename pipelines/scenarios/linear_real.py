"""Scenario 1: Frozen backbone, final layer trained on real data.

Proposal scenario 1: the baseline for final-layer training.
"""
from pipelines.runner import Scenario, main

SCENARIO = Scenario(
    name="linear_real",
    label="1",
    description="Frozen backbone, final layer trained on real data",
    main="linear", main_data=("real",),
)

if __name__ == "__main__":
    main(SCENARIO)
