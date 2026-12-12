"""Control 3B: as scenario 3, with the helper trained on plain Stable Diffusion 2.1 images (no DataDream).

Is DataDream's adaptation worth its cost for the helper? Needs data/synthetic_plain.
"""
from pipelines.runner import Scenario, main

SCENARIO = Scenario(
    name="scenario3b_linear_real_helper_plain_sd",
    description="Control 3B: as scenario 3, with the helper trained on plain Stable Diffusion 2.1 images (no DataDream)",
    main="linear", main_data=("real",), helper_data=("synthetic",), synthetic_set="plain",
    controls=('3',),
)

if __name__ == "__main__":
    main(SCENARIO)
