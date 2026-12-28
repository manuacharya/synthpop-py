import warnings

import numpy as np
import pandas as pd
import pytest

from synthpop.methods import CartMethod

pytestmark = pytest.mark.noautofixt


@pytest.mark.parametrize(
    ("values", "expected_warning"),
    [
        ([100, 101], False),
        ([2**24, 2**24 + 1], True),
        ([2**24, 2**24 + 2], False),
    ],
)
def test_cart_fit_integer_precision_warning(
    values, expected_warning
):
    X = pd.DataFrame({
        "value": np.repeat(values, 10).astype(np.int64)
    })

    y = pd.Series(
        ["A"] * 10 + ["B"] * 10,
        dtype="string",
        name="target",
    )

    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        model = CartMethod()
        model.fit(X, y)

    precision_warnings = [
        warning
        for warning in captured
        if "Integer predictor 'value'" in str(warning.message)
    ]

    assert len(precision_warnings) == int(expected_warning)
