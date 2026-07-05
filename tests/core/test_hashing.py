"""canonical_json / sha256_hex / content_hash (I2 foundations)."""

import hashlib
import json

import pytest
from hypothesis import given
from hypothesis import strategies as st

from raccord.core.errors import RaccordError
from raccord.core.hashing import canonical_json, content_hash, sha256_hex

_scalars = st.one_of(
    st.none(),
    st.booleans(),
    st.integers(min_value=-(2**53), max_value=2**53),
    st.floats(allow_nan=False, allow_infinity=False),
    st.text(),
)
_json_trees = st.recursive(
    _scalars,
    lambda children: st.one_of(
        st.lists(children, max_size=4),
        st.dictionaries(st.text(), children, max_size=4),
    ),
    max_leaves=20,
)


def test_key_order_does_not_matter() -> None:
    assert canonical_json({"b": 1, "a": 2}) == canonical_json({"a": 2, "b": 1})


def test_no_whitespace_drift() -> None:
    out = canonical_json({"a": [1, 2], "b": "x y"}).decode("utf-8")
    assert out == '{"a":[1,2],"b":"x y"}'


def test_int_and_float_are_distinct() -> None:
    assert canonical_json(1) != canonical_json(1.0)


def test_tuple_serializes_as_list() -> None:
    assert canonical_json((1, 2)) == canonical_json([1, 2])


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_floats_rejected(bad: float) -> None:
    with pytest.raises(RaccordError):
        canonical_json({"x": bad})


def test_non_string_dict_key_rejected() -> None:
    with pytest.raises(RaccordError):
        canonical_json({1: "x"})


def test_unsupported_type_rejected() -> None:
    with pytest.raises(RaccordError):
        canonical_json({"x": {1, 2}})


def test_unpaired_surrogate_rejected_as_raccord_error() -> None:
    # os.fsdecode on Windows can yield surrogateescape strings; they must
    # surface as RaccordError, not UnicodeEncodeError, at the API boundary.
    with pytest.raises(RaccordError, match="unencodable"):
        canonical_json({"note": "bad\ud800name"})


def test_sha256_hex_known_vector() -> None:
    assert sha256_hex(b"") == hashlib.sha256(b"").hexdigest()


def test_content_hash_is_sha256_of_canonical_json() -> None:
    obj = {"a": 1, "b": [True, None]}
    assert content_hash(obj) == sha256_hex(canonical_json(obj))


@given(_json_trees)
def test_canonical_json_is_a_fixpoint(tree: object) -> None:
    first = canonical_json(tree)
    assert canonical_json(json.loads(first.decode("utf-8"))) == first


@given(st.dictionaries(st.text(), _scalars, max_size=5))
def test_insertion_order_never_leaks(d: dict[str, object]) -> None:
    reordered = dict(reversed(list(d.items())))
    assert canonical_json(d) == canonical_json(reordered)
