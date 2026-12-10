"""Scenario 4: Full fine-tuning on real data only."""
from pipelines.runner import Scenario, main

SCENARIO = Scenario(
    name="scenario4_finetune_real",
    description="Full fine-tuning on real data only",
    main="finetune", main_data=("real",),
)

if __name__ == "__main__":
    main(SCENARIO)
