"""Scenario 5: Full fine-tuning on real and synthetic data."""
from pipelines.runner import Scenario, main

SCENARIO = Scenario(
    name="scenario5_finetune_mixed",
    description="Full fine-tuning on real and synthetic data",
    main="finetune", main_data=("real", "synthetic"),
)

if __name__ == "__main__":
    main(SCENARIO)
