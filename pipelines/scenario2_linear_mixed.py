"""Scenario 2: Frozen backbone, final layer trained on real and synthetic data."""
from pipelines.runner import Scenario, main

SCENARIO = Scenario(
    name="scenario2_linear_mixed",
    description="Frozen backbone, final layer trained on real and synthetic data",
    main="linear", main_data=("real", "synthetic"),
)

if __name__ == "__main__":
    main(SCENARIO)
