"""Control 0: zero-shot CLIP alone, no training and no helper.

How much does any training add? The floor for every scenario, and the base of zeroshot__helper_real and zeroshot__helper_real_synth.
"""
from pipelines.runner import Scenario, main

SCENARIO = Scenario(
    name="zeroshot",
    label="0",
    description="Control 0: zero-shot CLIP alone, no training and no helper",
    main="zeroshot",
    controls=('zeroshot__helper_real', 'zeroshot__helper_real_synth'),
)

if __name__ == "__main__":
    main(SCENARIO)
