# ------------------------------------------------------------------------
# Trackers
# Copyright (c) 2026 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------

import inspect
from typing import Any, ClassVar

import numpy as np
import pytest

from trackers.core.base import (
    BaseTracker,
    TrackerInfo,
    _extract_params_from_init,
    _nested_search_fields,
    _normalize_type,
    _parse_docstring_arguments,
)

from .shared_ids import ALL_TRACKER_IDS

# Raw docstring fixtures for TestParseDocstringArguments, kept as module-level
# constants (not inline in the parametrize list) because docformatter
# misidentifies bare triple-quoted strings in that position as real
# docstrings and reformats them, fighting ruff-format on every run.
_DOCSTRING_NO_ARGS_SECTION = """\
Some description without Args section.

Returns:
    Something.
"""

_DOCSTRING_SIMPLE_PARAM = """
Args:
    param1: Description of param1.
"""

_DOCSTRING_MULTILINE_DESCRIPTION = """
Args:
    param1: Description that spans
        multiple lines here.
"""

_DOCSTRING_MULTIPLE_PARAMS = """
Args:
    param1: First parameter.
    param2: Second parameter.
    param3: Third parameter.
"""

_DOCSTRING_ARGS_ENDS_AT_RETURNS = """
Args:
    param1: Description.

Returns:
    Something.
"""

_DOCSTRING_REAL_WORLD_TYPE = """
Args:
    lost_track_buffer: `int` specifying number of frames
        to buffer when track is lost.
"""

_DOCSTRING_PARAM_WITH_TYPE = """
Args:
    param1 (int): First parameter.
    param2 (str): Second parameter.
"""

_DOCSTRING_PARAM_OPTIONAL_TYPE = """
Args:
    param1 (int, optional): Optional integer.
"""

_DOCSTRING_DOTTED_PARAM = """
Args:
    config.threshold: The threshold value for detection.
    model.weights: Path to model weights file.
"""

_DOCSTRING_DESCRIPTION_WITH_COLON = """
Args:
    format_str: Use format: key=value for configuration.
    path: File path, e.g.: /home/user/file.txt
"""


class TestParseDocstringArguments:
    @pytest.mark.parametrize(
        ("docstring", "expected"),
        [
            # Empty docstring
            ("", {}),
            # No Args section
            (_DOCSTRING_NO_ARGS_SECTION, {}),
            # Simple param_name: description format
            (_DOCSTRING_SIMPLE_PARAM, {"param1": "Description of param1."}),
            # Multi-line description
            (_DOCSTRING_MULTILINE_DESCRIPTION, {"param1": "Description that spans multiple lines here."}),
            # Multiple parameters
            (
                _DOCSTRING_MULTIPLE_PARAMS,
                {"param1": "First parameter.", "param2": "Second parameter.", "param3": "Third parameter."},
            ),
            # Args section ends at Returns
            (_DOCSTRING_ARGS_ENDS_AT_RETURNS, {"param1": "Description."}),
            # Real-world style with type in description
            (
                _DOCSTRING_REAL_WORLD_TYPE,
                {"lost_track_buffer": "`int` specifying number of frames to buffer when track is lost."},
            ),
            # param (type): format
            (_DOCSTRING_PARAM_WITH_TYPE, {"param1": "First parameter.", "param2": "Second parameter."}),
            # param (type, optional): format
            (_DOCSTRING_PARAM_OPTIONAL_TYPE, {"param1": "Optional integer."}),
            # Dotted parameter name
            (
                _DOCSTRING_DOTTED_PARAM,
                {
                    "config.threshold": "The threshold value for detection.",
                    "model.weights": "Path to model weights file.",
                },
            ),
            # Description containing colon
            (
                _DOCSTRING_DESCRIPTION_WITH_COLON,
                {
                    "format_str": "Use format: key=value for configuration.",
                    "path": "File path, e.g.: /home/user/file.txt",
                },
            ),
        ],
    )
    def test_parse_docstring(self, docstring: str, expected: dict[str, str]) -> None:
        result = _parse_docstring_arguments(docstring)
        assert result == expected


class TestNormalizeType:
    @pytest.mark.parametrize(
        ("annotation", "default", "expected"),
        [
            # Simple types
            (int, None, int),
            (str, None, str),
            (float, None, float),
            # Optional types
            (int | None, None, int),
            (str | None, None, str),
            # Union with None
            (int | None, None, int),
            (str | None, None, str),
            # List and dict
            (list[int], None, list),
            (dict[str, int], None, dict),
            # Nested optional list
            (list[int] | None, None, list),
            # Tuple types
            (tuple[int, ...], None, tuple),
            (tuple[int, str], None, tuple),
            # Any with default value
            (Any, 42, int),
            (Any, "hello", str),
            (Any, None, Any),
        ],
    )
    def test_normalize_type(self, annotation: Any, default: Any, expected: type) -> None:
        """_normalize_type returns the expected base type for assorted annotations."""
        assert _normalize_type(annotation, default) == expected


class TestExtractParamsFromInit:
    def test_extract_params_with_defaults(self) -> None:
        class TestClass:
            def __init__(
                self,
                param1: int = 10,
                param2: float = 0.5,
                param3: str = "default",
            ) -> None:
                """
                Args:
                    param1: Integer parameter.
                    param2: Float parameter.
                    param3: String parameter.
                """
                pass

        params = _extract_params_from_init(TestClass)

        assert params["param1"].param_type is int
        assert params["param1"].default_value == 10
        assert "Integer parameter" in params["param1"].description

        assert params["param2"].param_type is float
        assert params["param2"].default_value == 0.5

        assert params["param3"].param_type is str
        assert params["param3"].default_value == "default"

    def test_extract_params_without_docstring(self) -> None:
        class TestClass:
            def __init__(self, param1: int = 10) -> None:
                pass

        params = _extract_params_from_init(TestClass)

        assert params["param1"].param_type is int
        assert params["param1"].default_value == 10
        assert params["param1"].description == ""

    def test_extract_params_infers_type_from_default(self) -> None:
        class TestClass:
            def __init__(self, param1=42) -> None:  # No type hint
                pass

        params = _extract_params_from_init(TestClass)

        assert params["param1"].param_type is int  # Inferred from default
        assert params["param1"].default_value == 42

    def test_excludes_self_parameter(self) -> None:
        class TestClass:
            def __init__(self, param1: int = 10) -> None:
                pass

        params = _extract_params_from_init(TestClass)

        assert "self" not in params
        assert len(params) == 1


class TestTrackerAutoRegistration:
    def test_tracker_alias_is_not_reassigned_to_a_child(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from trackers import McBytePlusPlusTracker

        monkeypatch.setattr(BaseTracker, "_registry", BaseTracker._registry.copy())
        original = BaseTracker._lookup_tracker("mcbyteplusplus")
        assert original is not None
        assert BaseTracker._lookup_tracker("mcbyte++") is original

        class CustomTracker(McBytePlusPlusTracker):
            tracker_id = "custom_mcbyteplusplus"

        child = BaseTracker._lookup_tracker("custom_mcbyteplusplus")
        assert child is not None and child.tracker_class is CustomTracker
        assert BaseTracker._lookup_tracker("mcbyte++") is original

    @pytest.mark.parametrize("tracker_id", ALL_TRACKER_IDS)
    def test_tracker_is_registered(self, tracker_id: str) -> None:
        from trackers import (  # noqa: F401
            BoTSORTTracker,
            ByteTrackTracker,
            CBIoUTracker,
            OCSORTTracker,
            SORTTracker,
        )

        assert tracker_id in BaseTracker._registered_trackers()

    @pytest.mark.parametrize("tracker_id", ALL_TRACKER_IDS)
    def test_lookup_tracker(self, tracker_id: str) -> None:
        from trackers import (  # noqa: F401
            BoTSORTTracker,
            ByteTrackTracker,
            CBIoUTracker,
            OCSORTTracker,
            SORTTracker,
        )

        info = BaseTracker._lookup_tracker(tracker_id)

        assert info is not None
        assert isinstance(info, TrackerInfo)
        assert "lost_track_buffer" in info.parameters

    def test_lookup_tracker_unknown_returns_none(self) -> None:
        info = BaseTracker._lookup_tracker("nonexistent")
        assert info is None

    def test_registered_trackers_returns_sorted_list(self) -> None:
        from trackers import (  # noqa: F401
            BoTSORTTracker,
            ByteTrackTracker,
            CBIoUTracker,
            OCSORTTracker,
            SORTTracker,
        )

        registered = BaseTracker._registered_trackers()

        assert isinstance(registered, list)
        assert registered == sorted(registered)

    @pytest.mark.parametrize("tracker_id", ALL_TRACKER_IDS)
    def test_tracker_params_have_descriptions(self, tracker_id: str) -> None:
        from trackers import CBIoUTracker  # noqa: F401

        info = BaseTracker._lookup_tracker(tracker_id)

        assert info is not None
        has_descriptions = any(p.description for p in info.parameters.values())
        assert has_descriptions


class TestSearchSpaceValidation:
    """Tests for search_space ClassVar validation in __init_subclass__."""

    def test_search_space_keys_match_init_params(self) -> None:
        """Registered trackers' search_space keys are valid __init__ params."""
        from trackers import (
            BoTSORTTracker,
            ByteTrackTracker,
            CBIoUTracker,
            OCSORTTracker,
            SORTTracker,
        )

        for tracker_cls in (
            ByteTrackTracker,
            SORTTracker,
            OCSORTTracker,
            BoTSORTTracker,
            CBIoUTracker,
        ):
            init_params = set(inspect.signature(tracker_cls.__init__).parameters) - {"self"}
            nested_fields = _nested_search_fields(tracker_cls)
            for key in tracker_cls.search_space:
                group, separator, field = key.partition(".")
                assert key in init_params or (separator and field in nested_fields.get(group, set())), (
                    f"{tracker_cls.__name__}.search_space has invalid key: {key}"
                )

    def test_search_space_invalid_key_raises_value_error(self) -> None:
        """A tracker with search_space key not in __init__ raises ValueError."""
        with pytest.raises(ValueError, match=r"search_space key .* is not a parameter"):

            class BadTracker(BaseTracker):
                tracker_id = "bad"
                search_space: ClassVar[dict[str, dict]] = {
                    "nonexistent_param": {
                        "type": "uniform",
                        "range": [0, 1],
                    }
                }

                def __init__(self) -> None:
                    pass

                def update(
                    self,
                    detections: Any,
                    frame: np.ndarray | None = None,
                    timestamp: float | None = None,
                ) -> Any:
                    return detections

                def reset(self) -> None:
                    pass

    def test_tracker_without_search_space_works(self) -> None:
        """Trackers without search_space are still valid."""

        class MinimalTracker(BaseTracker):
            tracker_id = "minimal"

            def __init__(self) -> None:
                pass

            def update(
                self,
                detections: Any,
                frame: np.ndarray | None = None,
                timestamp: float | None = None,
            ) -> Any:
                return detections

            def reset(self) -> None:
                pass

        assert not hasattr(MinimalTracker, "search_space") or getattr(MinimalTracker, "search_space", None) is None
        assert "minimal" in BaseTracker._registered_trackers()

    def test_tracker_with_empty_search_space_works(self) -> None:
        """Trackers with empty search_space skip validation."""

        class EmptySpaceTracker(BaseTracker):
            tracker_id = "empty_space"
            search_space: ClassVar[dict[str, dict]] = {}

            def __init__(self, x: int = 1) -> None:
                pass

            def update(
                self,
                detections: Any,
                frame: np.ndarray | None = None,
                timestamp: float | None = None,
            ) -> Any:
                return detections

            def reset(self) -> None:
                pass

        assert "empty_space" in BaseTracker._registered_trackers()

    @pytest.mark.parametrize(
        ("bad_spec", "match"),
        [
            (
                {"x": "not-a-dict"},
                r"must be a dict",
            ),
            (
                {"x": {"range": [0, 1]}},  # missing "type"
                r"missing required key 'type'",
            ),
            (
                {"x": {"type": "loguniform", "range": [0, 1]}},  # unknown type
                r"is not valid",
            ),
            (
                {"x": {"type": "uniform"}},  # missing "range"
                r"missing required key 'range'",
            ),
            (
                {"x": {"type": "uniform", "range": [1, 0]}},  # low >= high
                r"must have low < high",
            ),
            (
                {"x": {"type": "choice"}},  # missing "options"
                r"missing required key 'options'",
            ),
            (
                {"x": {"type": "choice", "options": []}},  # empty options
                r"non-empty",
            ),
            (
                {"x": {"type": "uniform", "range": [0, 1], "requires": "missing"}},
                r"\['requires'\] = 'missing' is not a parameter",
            ),
        ],
    )
    def test_invalid_search_space_value_schema_raises(self, bad_spec: dict, match: str) -> None:
        """Invalid search_space value dicts raise ValueError at class definition."""
        with pytest.raises(ValueError, match=match):

            class _BadValueTracker(BaseTracker):
                tracker_id = "_bad_value"
                search_space: ClassVar[dict[str, dict]] = bad_spec

                def __init__(self, x: int = 0) -> None:
                    pass

                def update(
                    self,
                    detections: Any,
                    frame: np.ndarray | None = None,
                    timestamp: float | None = None,
                ) -> Any:
                    return detections

                def reset(self) -> None:
                    pass


class TestTrackerInstantiation:
    @pytest.mark.parametrize("tracker_id", ALL_TRACKER_IDS)
    def test_instantiate_with_defaults(self, tracker_id: str) -> None:
        info = BaseTracker._lookup_tracker(tracker_id)
        assert info is not None
        tracker = info.tracker_class()

        assert tracker is not None
        assert hasattr(tracker, "update")
        assert hasattr(tracker, "reset")

    def test_instantiate_bytetrack_with_custom_params(self) -> None:
        info = BaseTracker._lookup_tracker("bytetrack")
        assert info is not None
        tracker = info.tracker_class(lost_track_buffer=60, frame_rate=60.0)  # type: ignore[call-arg]
        # max(1, ceil(60.0/30.0 * 60)) = 120
        assert tracker.maximum_frames_without_update == 120  # type: ignore[attr-defined]

    def test_instantiate_with_registry_params(self) -> None:
        """Test creating tracker with params dict like CLI would do."""
        info = BaseTracker._lookup_tracker("sort")
        assert info is not None

        kwargs = {name: param.default_value for name, param in info.parameters.items()}
        kwargs["lost_track_buffer"] = 50

        tracker = info.tracker_class(**kwargs)
        assert tracker is not None
