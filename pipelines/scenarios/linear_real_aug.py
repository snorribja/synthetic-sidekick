"""Control 2A: as linear_real_synth, with augmented real images in place of synthetic.

Does mixing in synthetic images beat mixing in augmented copies of the real images, at the same batch size and steps? Needs data/augmented (python -m pipelines.data.make_augmented).
"""
from pipelines.runner import Scenario, main

SCENARIO = Scenario(
    name="linear_real_aug",
    label="2A",
    description="Control 2A: as linear_real_synth, with augmented real images in place of synthetic",
    main="linear", main_data=("real", "synthetic"), synthetic_set="augmented",
    controls=('linear_real_synth',),
)

if __name__ == "__main__":
    main(SCENARIO)
