"""Control 0: zero-shot CLIP alone, no training and no helper.

How much does any training add? The floor for every scenario, and the base of 6 and 7.
"""
from pipelines.runner import Scenario, main

SCENARIO = Scenario(
    name="scenario0_zeroshot",
    description="Control 0: zero-shot CLIP alone, no training and no helper",
    main="zeroshot",
    controls=('6', '7'),
)

if __name__ == "__main__":
    main(SCENARIO)
