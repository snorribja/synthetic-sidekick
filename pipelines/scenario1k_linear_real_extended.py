"""Control 1K: as scenario 1, with more real training images per class (from extend_real.py).

Is a synthetic image worth as much as a real one? Compare with 2 and 3. Run with --extended-splits data/splits_real<N>; several N give the 1xk curve.
"""
from pipelines.runner import Scenario, main

SCENARIO = Scenario(
    name="scenario1k_linear_real_extended",
    description="Control 1K: as scenario 1, with more real training images per class (from extend_real.py)",
    main="linear", main_data=("real",), real_set="extended",
    controls=('1', '2', '3'),
)

if __name__ == "__main__":
    main(SCENARIO)
