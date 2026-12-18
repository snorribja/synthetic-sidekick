"""Control 7A: as zeroshot__helper_real_synth, with augmented real images in place of synthetic.

Does synthetic data help the zero-shot helper more than augmentation? Needs data/augmented (python -m pipelines.data.make_augmented).
"""
from pipelines.runner import Scenario, main

SCENARIO = Scenario(
    name="zeroshot__helper_real_aug",
    label="7A",
    description="Control 7A: as zeroshot__helper_real_synth, with augmented real images in place of synthetic",
    main="zeroshot", helper_data=("real", "synthetic"), synthetic_set="augmented",
    controls=('zeroshot__helper_real_synth',),
)

if __name__ == "__main__":
    main(SCENARIO)
