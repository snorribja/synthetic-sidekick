"""Scenario 6: Zero-shot classification with a helper trained on real data.

Proposal scenario 6: a helper on untouched CLIP, real data only.
"""
from pipelines.runner import Scenario, main

SCENARIO = Scenario(
    name="zeroshot__helper_real",
    label="6",
    description="Zero-shot classification with a helper trained on real data",
    main="zeroshot", helper_data=("real",),
)

if __name__ == "__main__":
    main(SCENARIO)
