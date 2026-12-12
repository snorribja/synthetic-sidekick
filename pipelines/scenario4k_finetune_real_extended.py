"""Control 4K: as scenario 4, with more real training images per class (from extend_real.py).

The same question as 1K, for full fine-tuning. Compare with 5 and 8.
"""
from pipelines.runner import Scenario, main

SCENARIO = Scenario(
    name="scenario4k_finetune_real_extended",
    description="Control 4K: as scenario 4, with more real training images per class (from extend_real.py)",
    main="finetune", main_data=("real",), real_set="extended",
    controls=('4', '5', '8'),
)

if __name__ == "__main__":
    main(SCENARIO)
