"""Control 1K: as linear_real, with more real training images per class.

Is a synthetic image worth as much as a real one? Several --extended-splits give the 1xk curve. Needs extended splits (python -m pipelines.data.extend_real); run with --extended-splits data/splits_real<N>.
"""
from pipelines.runner import Scenario, main

SCENARIO = Scenario(
    name="linear_extrareal",
    label="1K",
    description="Control 1K: as linear_real, with more real training images per class",
    main="linear", main_data=("real",), real_set="extended",
    controls=('linear_real', 'linear_real_synth', 'linear_real__helper_synth'),
)

if __name__ == "__main__":
    main(SCENARIO)
