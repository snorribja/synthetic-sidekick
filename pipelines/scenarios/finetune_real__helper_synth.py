"""Scenario 8: Full fine-tuning on real data only, helper trained on synthetic data only.

Proposal scenario 8: synthetic data kept in a helper, after full fine-tuning. The main model
is scenario 4's, loaded if it was saved (same seed and settings) rather than trained again.
"""
from pipelines.runner import Scenario, main

SCENARIO = Scenario(
    name="finetune_real__helper_synth",
    label="8",
    description="Full fine-tuning on real data only, helper trained on synthetic data only",
    main="finetune", main_data=("real",), helper_data=("synthetic",),
)

if __name__ == "__main__":
    main(SCENARIO)
