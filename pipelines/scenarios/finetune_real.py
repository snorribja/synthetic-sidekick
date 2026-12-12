"""Scenario 4: Full fine-tuning on real data only.

Proposal scenario 4: the baseline for full fine-tuning. Its fine-tuned model is saved and
reused by scenarios 8 and 8C (same seed and settings), which add a helper on top.
"""
from pipelines.runner import Scenario, main

SCENARIO = Scenario(
    name="finetune_real",
    label="4",
    description="Full fine-tuning on real data only",
    main="finetune", main_data=("real",),
)

if __name__ == "__main__":
    main(SCENARIO)
