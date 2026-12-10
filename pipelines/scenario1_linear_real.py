"""Scenario 1: Frozen backbone, final layer trained on real data."""
from pipelines.runner import Scenario, main

SCENARIO = Scenario(
    name="scenario1_linear_real",
    description="Frozen backbone, final layer trained on real data",
    main="linear", main_data=("real",),
)

if __name__ == "__main__":
    main(SCENARIO)
