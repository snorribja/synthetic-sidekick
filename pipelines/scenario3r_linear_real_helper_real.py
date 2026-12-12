"""Control 3R: frozen backbone, final layer trained on real data, helper trained on real data.

Is scenario 3's gain from the synthetic images, or just from combining a second model? Same as 3 with the helper's synthetic data swapped for the real data.
"""
from pipelines.runner import Scenario, main

SCENARIO = Scenario(
    name="scenario3r_linear_real_helper_real",
    description="Control 3R: frozen backbone, final layer trained on real data, helper trained on real data",
    main="linear", main_data=("real",), helper_data=("real",),
    controls=('1', '3'),
)

if __name__ == "__main__":
    main(SCENARIO)
