"""Control 8R: full fine-tuning on real data, helper trained on real data.

The same question as 3R, for scenario 8.
"""
from pipelines.runner import Scenario, main

SCENARIO = Scenario(
    name="scenario8r_finetune_real_helper_real",
    description="Control 8R: full fine-tuning on real data, helper trained on real data",
    main="finetune", main_data=("real",), helper_data=("real",),
    controls=('4', '8'),
)

if __name__ == "__main__":
    main(SCENARIO)
