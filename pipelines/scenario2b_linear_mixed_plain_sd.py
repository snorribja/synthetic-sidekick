"""Control 2B: as scenario 2, with synthetic images from plain Stable Diffusion 2.1 (no DataDream).

Is DataDream's adaptation worth its cost when mixing? Needs data/synthetic_plain (bash datadream.sh generate-plain, collect-plain).
"""
from pipelines.runner import Scenario, main

SCENARIO = Scenario(
    name="scenario2b_linear_mixed_plain_sd",
    description="Control 2B: as scenario 2, with synthetic images from plain Stable Diffusion 2.1 (no DataDream)",
    main="linear", main_data=("real", "synthetic"), synthetic_set="plain",
    controls=('2',),
)

if __name__ == "__main__":
    main(SCENARIO)
