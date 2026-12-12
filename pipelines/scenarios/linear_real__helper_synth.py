"""Scenario 3: Frozen backbone, final layer trained on real data, helper trained on synthetic data.

Proposal scenario 3: synthetic data kept in a separate helper.
"""
from pipelines.runner import Scenario, main

SCENARIO = Scenario(
    name="linear_real__helper_synth",
    label="3",
    description="Frozen backbone, final layer trained on real data, helper trained on synthetic data",
    main="linear", main_data=("real",), helper_data=("synthetic",),
)

if __name__ == "__main__":
    main(SCENARIO)
