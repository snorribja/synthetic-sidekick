"""Scenario 7: Zero-shot classification with a helper trained on real and synthetic data.

Proposal scenario 7: the same helper with synthetic data added.
"""
from pipelines.runner import Scenario, main

SCENARIO = Scenario(
    name="zeroshot__helper_real_synth",
    label="7",
    description="Zero-shot classification with a helper trained on real and synthetic data",
    main="zeroshot", helper_data=("real", "synthetic"),
)

if __name__ == "__main__":
    main(SCENARIO)
