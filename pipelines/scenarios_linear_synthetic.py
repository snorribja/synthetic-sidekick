"""Control S: frozen backbone, final layer trained on synthetic data only.

How much real-world information do the synthetic images carry on their own? Compare with 0 and 1.
"""
from pipelines.runner import Scenario, main

SCENARIO = Scenario(
    name="scenarios_linear_synthetic",
    description="Control S: frozen backbone, final layer trained on synthetic data only",
    main="linear", main_data=("synthetic",),
    controls=('0', '1', '2'),
)

if __name__ == "__main__":
    main(SCENARIO)
