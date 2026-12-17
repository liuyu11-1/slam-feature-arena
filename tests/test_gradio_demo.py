"""Check Studio's visible presets and event bindings without downloading weights."""

import inspect
import json
import os

import pytest

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
gr = pytest.importorskip("gradio")
import app
from src.core import REGISTRY


def test_demo_and_bindings():
    demo = app.build_demo()
    config = demo.get_config_file()
    json.dumps(config)
    assert len(config["dependencies"]) == 3
    run = max(config["dependencies"], key=lambda dep: len(dep["inputs"]))
    assert len(run["outputs"]) == 2
    assert len(run["inputs"]) == len(inspect.signature(app.run_pipeline_ui).parameters)
    assert len(run["inputs"]) == 11
    dropdowns = [c["props"] for c in config["components"] if c["type"] == "dropdown"]
    choices = [q[0] if isinstance(q, (tuple, list)) else q for q in dropdowns[0]["choices"]]
    assert choices == list(app.PRESETS)
    assert "SuperPoint 自适应 + 曝光补偿 LK" in choices
    assert "SuperPoint 网格选点 + LightGlue" in choices


def test_presets_can_update_the_matcher():
    for name, (extractor, matcher) in app.PRESETS.items():
        assert matcher in REGISTRY.get_compatible_matchers(extractor), name
        ext, selection, description = app._apply_preset(name)
        assert ext == extractor and extractor in description
        assert selection["value"] == matcher and matcher in selection["choices"]
        choices, _ = app._on_extractor_change(extractor)
        assert matcher in choices["choices"]
