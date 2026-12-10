"""Scenario 6: Zero-shot classification with a helper trained on real data."""
from pipelines.runner import Scenario, main

SCENARIO = Scenario(
    name="scenario6_zeroshot_helper_real",
    description="Zero-shot classification with a helper trained on real data",
    main="zeroshot", helper_data=("real",),
)

if __name__ == "__main__":
    main(SCENARIO)
