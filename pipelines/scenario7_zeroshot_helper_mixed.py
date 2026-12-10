"""Scenario 7: Zero-shot classification with a helper trained on real and synthetic data."""
from pipelines.runner import Scenario, main

SCENARIO = Scenario(
    name="scenario7_zeroshot_helper_mixed",
    description="Zero-shot classification with a helper trained on real and synthetic data",
    main="zeroshot", helper_data=("real", "synthetic"),
)

if __name__ == "__main__":
    main(SCENARIO)
