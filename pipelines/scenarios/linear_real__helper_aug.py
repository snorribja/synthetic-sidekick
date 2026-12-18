"""Control 3C: as linear_real__helper_synth, with the helper trained on augmented real images.

Does a synthetic helper beat an ordinary second head trained on augmented real images? Needs data/augmented (python -m pipelines.data.make_augmented).
"""
from pipelines.runner import Scenario, main

SCENARIO = Scenario(
    name="linear_real__helper_aug",
    label="3C",
    description="Control 3C: as linear_real__helper_synth, with the helper trained on augmented real images",
    main="linear", main_data=("real",), helper_data=("synthetic",), synthetic_set="augmented",
    controls=('linear_real__helper_synth',),
)

if __name__ == "__main__":
    main(SCENARIO)
