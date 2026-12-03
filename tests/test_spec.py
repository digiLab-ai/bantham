import json

import pytest

from bantham.spec import ModelSpec, encode_roles
from conftest import LEVELS, make_spec


def test_metadata_round_trip():
    spec = make_spec()
    again = ModelSpec.from_metadata(spec.to_metadata())
    assert again == spec
    assert again.quantile_levels == LEVELS
    assert again.parameters == 1234


def test_derived_quantities():
    spec = make_spec()
    assert spec.window_length == 40
    assert spec.n_patches == 10
    assert spec.median_index == 3
    assert spec.level_index(0.9) == 5
    with pytest.raises(KeyError):
        spec.level_index(0.33)


def test_validation():
    with pytest.raises(ValueError):
        make_spec(patch=3)  # does not divide 40
    with pytest.raises(ValueError):
        make_spec(quantile_levels=(0.5, 0.1))  # not ascending
    with pytest.raises(ValueError):
        make_spec(quantile_levels=(0.0, 0.5))  # not inside (0, 1)
    with pytest.raises(KeyError):
        ModelSpec.from_metadata({"context_length": "32"})


def test_json_sidecar(tmp_path):
    spec = make_spec()
    config = {k: v for k, v in spec.to_dict().items() if k != "extra"}
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    assert ModelSpec.from_json(path) == spec


def test_extra_metadata_is_kept():
    props = make_spec().to_metadata() | {"git_sha": "abc123"}
    spec = ModelSpec.from_metadata(props)
    assert spec.extra == {"git_sha": "abc123"}
    assert spec.to_metadata()["git_sha"] == "abc123"


def test_encode_roles():
    assert encode_roles(["target", "past", "future"]) == [0, 1, 2]
    assert encode_roles([0, 2]) == [0, 2]
    with pytest.raises(ValueError):
        encode_roles(["past"])  # no target
    with pytest.raises(ValueError):
        encode_roles(["targets"])
    with pytest.raises(ValueError):
        encode_roles([])


def test_scaling_is_read_from_metadata_and_defaults_to_relative():
    spec = make_spec()
    assert spec.scaling == "relative"
    props = spec.to_metadata()
    assert props["scaling"] == "relative"
    del props["scaling"]  # graphs exported before the key existed
    assert ModelSpec.from_metadata(props).scaling == "relative"
    props["scaling"] = "absolute"
    absolute = ModelSpec.from_metadata(props)
    assert absolute.scaling == "absolute" and "scaling" not in absolute.extra
    with pytest.raises(ValueError, match="scaling"):
        make_spec(scaling="log")
