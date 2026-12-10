"""Scenario 3: Frozen backbone, final layer trained on real data, helper trained on synthetic data."""
from pipelines.runner import Scenario, main

SCENARIO = Scenario(
    name="scenario3_linear_real_helper_synthetic",
    description="Frozen backbone, final layer trained on real data, helper trained on synthetic data",
    main="linear", main_data=("real",), helper_data=("synthetic",),
)

if __name__ == "__main__":
    main(SCENARIO)
