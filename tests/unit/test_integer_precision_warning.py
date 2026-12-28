import warnings

import pandas as pd
import pytest

from synthpop.utils import _warn_on_integer_precision_loss

pytestmark = pytest.mark.noautofixt


@pytest.mark.parametrize(
    ("values", "dtype", "expected_warning"),
    [
        ([100, 101], "int32", False),
        ([2**24, 2**24 + 1], "int32", True),
        ([2**24, 2**24 + 2], "int64", False),
        ([-2**24 - 1], "int64", True),
        ([-2**63], "int64", False),
        ([2**63 - 1], "int64", True),
        ([2**64 - 1], "uint64", True),
        ([2**63], "uint64", False),
        ([2**24 + 1, None], "Int64", True),
        ([100.5, 101.5], "float64", False),
        (["A", "B"], "string", False),
    ],
)
def test_integer_precision_warning(
    values, dtype, expected_warning
):
    column = pd.Series(values, dtype=dtype, name="value")

    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        _warn_on_integer_precision_loss(column)

    if expected_warning:
        assert len(captured) == 1
        assert captured[0].category is UserWarning
        assert "Integer predictor 'value'" in str(captured[0].message)
    else:
        assert not captured
