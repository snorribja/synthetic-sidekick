"""Control S: frozen backbone, final layer trained on synthetic data only.

How much real-world information do the synthetic images carry on their own? Compare with zeroshot and linear_real.
"""
from pipelines.runner import Scenario, main

SCENARIO = Scenario(
    name="linear_synth",
    label="S",
    description="Control S: frozen backbone, final layer trained on synthetic data only",
    main="linear", main_data=("synthetic",),
    controls=('zeroshot', 'linear_real', 'linear_real_synth'),
)

if __name__ == "__main__":
    main(SCENARIO)
