"""Scenario 8: Full fine-tuning on real data only, helper trained on synthetic data only."""
from pipelines.runner import Scenario, main

SCENARIO = Scenario(
    name="scenario8_finetune_real_helper_synthetic",
    description="Full fine-tuning on real data only, helper trained on synthetic data only",
    main="finetune", main_data=("real",), helper_data=("synthetic",),
)

if __name__ == "__main__":
    main(SCENARIO)
