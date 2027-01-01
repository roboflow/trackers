# ------------------------------------------------------------------------
# Trackers
# Copyright (c) 2026 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------

from __future__ import annotations

import copy
import inspect
import math
import re
import sys
import types
import warnings
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, fields, is_dataclass
from decimal import Decimal
from functools import partialmethod
from numbers import Real
from typing import Any, ClassVar, Protocol, Union, cast, get_args, get_origin, get_type_hints

import numpy as np
import supervision as sv

from trackers.utils.base_tracklet import (
    _LOST_TRACK_BUDGET_TOLERANCE_SECONDS,
    _TIMESTAMP_FLOAT_TOLERANCE_SECONDS,
    _TIMESTAMP_ROUNDING_TOLERANCE_SECONDS,
    BaseTracklet,
)
from trackers.utils.predict_timing import PredictTiming


@dataclass
class ParameterInfo:
    """Holds metadata for a single tracker parameter.

    Stores the type, default value, and description extracted from the tracker's __init__ signature and docstring.
    """

    param_type: type
    default_value: Any
    description: str


class TrackerParameters(dict[str, ParameterInfo]):
    """Tracker parameter mapping with CLI-only filtering for IoU metrics."""

    def items(self) -> Iterator[tuple[str, ParameterInfo]]:  # type: ignore[override]
        try:
            from trackers.utils.iou import BaseIoU
        except ImportError:
            yield from super().items()
            return

        for name, param_info in super().items():
            param_type = param_info.param_type
            if isinstance(param_type, type) and issubclass(param_type, BaseIoU):
                continue
            yield name, param_info


@dataclass
class TrackerInfo:
    """Holds a tracker class and its extracted parameter metadata.

    Used by the CLI to discover available trackers and their configurable options without instantiating them.
    """

    tracker_class: type[BaseTracker]
    parameters: dict[str, ParameterInfo]


# Pattern: leading whitespace, optional backticks, param name (supports dotted),
# optional (type info), colon, and captures description
_PARAM_START_PATTERN = re.compile(r"^\s*`?(\w+(?:\.\w+)*)`?\s*(?:\([^)]*\))?\s*:\s*(.*)$")


def _parse_docstring_arguments(docstring: str) -> dict[str, str]:
    """Extract parameter-to-description mapping from Google-style Args section.

    Supports multiple formats including `param: desc`, `param (type): desc`,
    and multi-line descriptions with proper continuation handling.

    Args:
        docstring: Raw docstring text to parse.

    Returns:
        Mapping of parameter names to their description strings.
        Empty dict if no Args section is found in the docstring.
    """
    if not docstring:
        return {}

    result: dict[str, str] = {}
    lines = docstring.splitlines()
    i = 0
    n = len(lines)

    # Find Args: section
    while i < n:
        if lines[i].strip() == "Args:":
            i += 1
            break
        i += 1

    if i == n:
        return {}

    current_param: str | None = None
    current_desc_parts: list[str] = []

    while i < n:
        line = lines[i].rstrip()
        stripped = line.strip()

        if not stripped:
            i += 1
            continue

        if stripped in (
            "Returns:",
            "Yields:",
            "Raises:",
            "Attributes:",
            "Note:",
            "Notes:",
            "Example:",
            "Examples:",
            "See Also:",
        ):
            break

        match = _PARAM_START_PATTERN.match(line)
        if match:
            if current_param:
                result[current_param] = " ".join(current_desc_parts).strip()
            current_param = match.group(1)
            desc_first = match.group(2).strip()
            current_desc_parts = [desc_first] if desc_first else []
        elif current_param:
            current_desc_parts.append(stripped)

        i += 1

    if current_param:
        result[current_param] = " ".join(current_desc_parts).strip()

    return result


def _normalize_type(annotation: Any, default: Any) -> Any:
    """Unwrap Optional/Union/generics to base type for CLI argument parsing.

    Converts complex annotations like Optional[int], list[str], or int | None
    to their base types (int, list, int) suitable for argparse type conversion.

    Args:
        annotation: Type annotation to simplify.
        default: Default value used for fallback type inference when
            annotation is Any or cannot be resolved.

    Returns:
        Simplified type (e.g., int, str, list) suitable for argparse type
        conversion, or Any if the annotation cannot be resolved to a concrete
        type.
    """
    origin = get_origin(annotation)
    args = get_args(annotation)

    if origin is None:
        if annotation is Any and default is not None:
            return type(default)
        return annotation if isinstance(annotation, type) else Any

    # Handle Union types (typing.Union and Python 3.10+ int | None syntax)
    union_type = getattr(types, "UnionType", None)
    if origin is Union or (union_type is not None and origin is union_type):
        non_none = [a for a in args if a is not type(None)]
        if non_none:
            return _normalize_type(non_none[0], default)
        return Any

    if origin in (list, tuple, set, frozenset):
        return origin

    if origin is dict:
        return dict

    if default is not None:
        return type(default)
    return Any


def _extract_params_from_init(cls: type) -> dict[str, ParameterInfo]:
    """Introspect __init__ signature and docstring to build parameter metadata.

    Combines type hints, default values, and docstring descriptions into a
    structured format. Falls back to class docstring if __init__ has none.

    Args:
        cls: Class whose __init__ to analyze.

    Returns:
        Mapping of parameter names to ParameterInfo objects, excluding
        the ``self`` parameter.
    """
    sig = inspect.signature(cls.__init__)  # type: ignore[misc]

    try:
        from typing import get_type_hints

        type_hints = get_type_hints(cls.__init__)  # type: ignore[misc]
    except Exception:
        type_hints = {}

    # Check __init__ docstring first, then fall back to class docstring
    init_doc = cls.__init__.__doc__ or ""  # type: ignore[misc]
    class_doc = cls.__doc__ or ""
    param_docs = _parse_docstring_arguments(init_doc) or _parse_docstring_arguments(class_doc)

    params: dict[str, ParameterInfo] = {}
    for name, param in sig.parameters.items():
        if name == "self":
            continue

        default = param.default if param.default is not inspect.Parameter.empty else None

        annotation = type_hints.get(name, Any)
        param_type = _normalize_type(annotation, default)

        # Fallback: infer from default if annotation is Any
        if param_type is Any and default is not None:
            param_type = type(default)

        description = param_docs.get(name, "")

        params[name] = ParameterInfo(param_type=param_type, default_value=default, description=description)

    return params


_VALID_SPACE_TYPES: frozenset[str] = frozenset({"randint", "uniform", "choice"})


def _nested_search_fields(tracker_class: type[BaseTracker]) -> dict[str, set[str]]:
    """Return dataclass fields reachable through a tracker's constructor."""
    try:
        hints = get_type_hints(tracker_class.__init__)
    except (NameError, TypeError):
        return {}
    return {
        name: {field.name for field in fields(part)}
        for name, hint in hints.items()
        for part in (get_args(hint) or (hint,))
        if isinstance(part, type) and is_dataclass(part)
    }


def _validate_search_space_entry(
    cls_name: str, key: str, spec: Any, init_params: set[str], nested_fields: dict[str, set[str]] | None = None
) -> None:
    group, separator, field = key.partition(".")
    valid_nested = bool(separator and field in (nested_fields or {}).get(group, set()))
    if key not in init_params and not valid_nested:
        raise ValueError(
            f"{cls_name}: search_space key {key!r} is not a "
            f"parameter of __init__. "
            f"Valid parameters: {sorted(init_params)}"
        )
    if not isinstance(spec, dict):
        raise ValueError(f"{cls_name}: search_space[{key!r}] must be a dict, got {type(spec).__name__!r}")
    if "type" not in spec:
        raise ValueError(
            f"{cls_name}: search_space[{key!r}] missing required key 'type'. Valid types: {sorted(_VALID_SPACE_TYPES)}"
        )
    if spec["type"] not in _VALID_SPACE_TYPES:
        raise ValueError(
            f"{cls_name}: search_space[{key!r}]['type'] = "
            f"{spec['type']!r} is not valid. "
            f"Valid types: {sorted(_VALID_SPACE_TYPES)}"
        )
    requires = spec.get("requires")
    if requires is not None and requires not in init_params:
        raise ValueError(
            f"{cls_name}: search_space[{key!r}]['requires'] = {requires!r} is not a parameter of __init__. "
            f"Valid parameters: {sorted(init_params)}"
        )
    space_type = spec["type"]
    if space_type == "choice":
        if "options" not in spec:
            raise ValueError(f"{cls_name}: search_space[{key!r}] with type 'choice' missing required key 'options'")
        opts = spec["options"]
        if isinstance(opts, (str, bytes)):
            raise ValueError(
                f"{cls_name}: search_space[{key!r}]['options'] must be "
                f"a sequence of choices, not {type(opts).__name__!r}"
            )
        try:
            n_opts = len(opts)
        except TypeError as exc:
            raise ValueError(
                f"{cls_name}: search_space[{key!r}]['options'] must be a sized sequence, got {type(opts).__name__!r}"
            ) from exc
        if n_opts < 1:
            raise ValueError(f"{cls_name}: search_space[{key!r}]['options'] must be non-empty, got {opts!r}")
        return

    if "range" not in spec:
        raise ValueError(f"{cls_name}: search_space[{key!r}] missing required key 'range'")
    rng = spec["range"]
    if not (hasattr(rng, "__len__") and len(rng) == 2):
        raise ValueError(f"{cls_name}: search_space[{key!r}]['range'] must be a 2-element sequence, got {rng!r}")
    if rng[0] >= rng[1]:
        raise ValueError(f"{cls_name}: search_space[{key!r}]['range'] must have low < high, got {rng!r}")
    if space_type == "randint":
        _check_randint_bounds(f"{cls_name}: search_space[{key!r}]['range']", rng)


def _is_whole_number(value: Any) -> bool:
    """Return whether ``value`` is a finite number without a fractional part."""
    # `Decimal` is not registered as `Real`, and its `%` raises for infinity and for large values.
    if isinstance(value, Decimal):
        return value.is_finite() and value == value.to_integral_value()
    return isinstance(value, Real) and value % 1 == 0


def _check_randint_bounds(label: str, rng: Any) -> None:
    """Check the two bounds of a ``randint`` search range.

    Args:
        label: Setting named in the messages.
        rng: The two bounds.

    Raises:
        ValueError: If a bound cannot be cut to a whole number.
    """
    if all(_is_whole_number(bound) for bound in rng):
        return
    message = f"{label} with type 'randint' must have whole-number bounds, got {rng!r}"
    try:
        cut = [int(bound) for bound in rng]
    except (TypeError, ValueError, OverflowError) as e:
        raise ValueError(message) from e
    # Optuna cuts such a bound, so the value it tries can lie outside the requested range.
    warnings.warn(
        f"{message}. It is cut to {cut}. Deprecated since 2.7.3: from 2.10.0 this raises ValueError.",
        FutureWarning,
        stacklevel=4,
    )


_CONFIDENCE_SETTINGS = ("track_activation_threshold", "high_conf_det_threshold")
_IOU_SETTINGS = (
    "minimum_iou_threshold",
    "minimum_iou_threshold_first_assoc",
    "minimum_iou_threshold_second_assoc",
    "minimum_iou_threshold_unconfirmed_assoc",
)
# Compared with the IoU after score and appearance fusion, not with the IoU itself.
_FUSED_IOU_SETTINGS = ("minimum_iou_threshold_first_assoc", "minimum_iou_threshold_unconfirmed_assoc")


def _missing_members(value: Any, names: Sequence[str]) -> str:
    """Return the names that ``value`` does not have, separated by commas."""
    return ", ".join(name for name in names if not hasattr(value, name))


def _builds_itself(value: type) -> bool:
    """Return whether calling the class builds it the standard way, without its own `__new__` or metaclass `__call__`.

    Classes written in C, such as `list`, have a built-in `__new__`.
    """
    return inspect.isbuiltin(value.__new__) and type(value).__call__ is type.__call__


def _check_state_estimator_class(value: Any, members: Sequence[str]) -> None:
    """Check that ``value`` can build a state estimator from a box.

    A class is called once with a sample box to check what it builds. A class with its own `__new__` or a metaclass
    `__call__`, and any other callable, is only checked for taking a box: it may hand out prepared estimators, so a call
    here would change what the first detection gets.

    Args:
        value: The ``state_estimator_class`` setting: a class or any other callable that takes a box.
        members: Attributes and methods that the tracker uses on an estimator.

    Raises:
        TypeError: If ``value`` is not callable, cannot be called with a box, or is a class whose result lacks one of
            ``members``.
    """
    expected = "state_estimator_class must be a state estimator class such as XYXYStateEstimator"
    if not callable(value):
        raise TypeError(f"{expected}, got {value!r}")
    if not isinstance(value, type) or not _builds_itself(value):
        if not _accepts_box(value):
            raise TypeError(f"{expected}, got {value!r}, which cannot be called with a box")
        return
    try:
        estimator = value(np.array([0.0, 0.0, 10.0, 10.0]))
    except Exception as e:
        message = f"{expected}, got {value!r}, which fails for a box: {e}"
        if not _accepts_box(value):
            raise TypeError(message) from e
        # A class may refuse the sample box and still work for the boxes of a video.
        warnings.warn(
            f"{message}. Deprecated since 2.7.3: from 2.10.0 this raises TypeError. Make it accept the box "
            "[0, 0, 10, 10].",
            FutureWarning,
            stacklevel=4,
        )
        return
    if missing := _missing_members(estimator, members):
        raise TypeError(f"{expected}, got {value!r}, which returns {type(estimator).__name__} without {missing}")


def _accepts_box(value: Callable[..., Any]) -> bool:
    """Return whether ``value`` can be called with one box, whatever it then does with it."""
    # An abstract class cannot be built, unless its own `__new__` or metaclass `__call__` builds another class.
    if isinstance(value, type) and inspect.isabstract(value) and _builds_itself(value):
        return False
    descriptor = inspect.getattr_static(type(value), "__call__", None)
    try:
        # Some Python versions drop an argument when inspecting a callable instance with a special descriptor.
        # Bind the descriptor on the class directly, as the special call bypasses instance attribute lookup.
        target = (
            descriptor.__get__(value, type(value))
            if isinstance(descriptor, (staticmethod, classmethod, partialmethod))
            else value
        )
        # A wrapper is called with its own signature, not with that of the function it wraps.
        signature = inspect.signature(target, follow_wrapped=False)
    except Exception:  # For example an annotation that cannot be resolved. Leave the call to the first detection.
        return True
    try:
        signature.bind(None)
    except TypeError:
        return False
    return True


def _needs_instance(value: Any, method: str) -> bool:
    """Return whether ``value`` is a class whose ``method`` can only be called on an instance of it."""
    # A static method also reads as a function from the class, so look at what the class stores. A method that comes
    # from the metaclass is stored as a function too, but reads as bound to the class.
    if not isinstance(value, type):
        return False
    stored = inspect.getattr_static(value, method, None)
    # A plain function without `self`, such as `compute = box_iou`, works on the class as it is.
    return (
        inspect.isfunction(stored)
        and next(iter(inspect.signature(stored).parameters), None) == "self"
        and not inspect.ismethod(getattr(value, method, None))
    )


def _check_iou(value: Any, methods: Sequence[str]) -> None:
    """Check that ``value`` can be used as an IoU metric.

    Args:
        value: The ``iou`` setting.
        methods: Methods that the tracker calls on it.

    Raises:
        TypeError: If one of ``methods`` is missing or not callable, or ``value`` is a metric class where an instance
            is needed.
    """
    # A class such as `GIoU` has the methods too, but most of them need an instance.
    if any(_needs_instance(value, name) for name in methods):
        raise TypeError(f"iou must be an IoU metric instance, got a class; pass iou={value.__name__}()")
    if missing := ", ".join(name for name in methods if not callable(getattr(value, name, None))):
        raise TypeError(f"iou must be an IoU metric instance such as IoU() or GIoU(), got {value!r} without {missing}")


class TrackletProtocol(Protocol):
    """Contract every tracklet in ``BaseTracker.tracks`` must satisfy."""

    tracker_id: int

    def get_state_bbox(self) -> np.ndarray: ...


class BaseTracker(ABC):
    """Abstract tracker with auto-registration via tracker_id class variable.

    Subclasses that define `tracker_id` are automatically registered and
    become discoverable. Parameter metadata is extracted from __init__ for
    CLI integration.

    Attributes:
        tracker_id: Unique identifier for the tracker. Subclasses must define
            this to be registered.
        search_space: Hyperparameter search space for tuning. Each key must
            match an `__init__` parameter. Values are dicts with `type`
            ``"randint"`` or ``"uniform"`` and ``range`` ``[low, high]``, or
            `type` ``"choice"`` and ``options`` (non-empty sequence of
            categorical values for Optuna). An entry may also set
            ``requires`` to the name of another `__init__` parameter; the
            tuner then samples it only when that parameter is passed, as
            BoT-SORT does for its ReID thresholds and ``reid_model``.
        tracks: List of alive tracklets after each `update()`. Each element
            must satisfy `TrackletProtocol` (exposes `.tracker_id: int` and
            `.get_state_bbox() -> np.ndarray`). Subclasses must initialise
            this as an empty list in `__init__`. Override `tracked_objects`
            if using a different internal container.
    """

    _registry: ClassVar[dict[str, TrackerInfo]] = {}
    tracker_id: ClassVar[str | None] = None
    search_space: ClassVar[dict[str, dict] | None] = None
    # What the tracker uses on its state estimators and its IoU metric, checked by `_validate_settings`.
    _estimator_members: ClassVar[tuple[str, ...]] = ("kf", "predict", "set_kf_covariances", "state_to_bbox", "update")
    _iou_methods: ClassVar[tuple[str, ...]] = ("compute",)
    # list[Any]: elements satisfy TrackletProtocol; list is invariant so
    # list[ConcreteTracklet] in subclasses rejects list[TrackletProtocol] base.
    tracks: list[Any]
    maximum_frames_without_update: int
    maximum_time_without_update: float | None
    minimum_consecutive_frames: int
    _next_track_id: int

    @staticmethod
    def _compute_maximum_frames_without_update(
        lost_track_buffer: int,
        frame_rate: float,
    ) -> int:
        """Scale positive lost-track buffers without changing explicit zero-buffer configs.

        Args:
            lost_track_buffer: Non-negative buffer length expressed in 30 FPS frames.
                Zero means no missed-frame grace period.
            frame_rate: Actual video frame rate in frames per second. Must be
                finite and strictly positive.

        Returns:
            Scaled maximum number of missed frames before a confirmed track expires.
            Returns zero when ``lost_track_buffer`` is zero; otherwise returns
            ``max(1, ceil(frame_rate / 30.0 * lost_track_buffer))`` to ensure at
            least one frame of grace for any positive buffer at any frame rate.

        Raises:
            ValueError: If ``lost_track_buffer`` is negative.
            ValueError: If ``frame_rate`` is not finite or is not strictly positive.
            ValueError: If the scaled product overflows to infinity for extreme inputs.

        Examples:
            >>> BaseTracker._compute_maximum_frames_without_update(30, 30.0)
            30
            >>> BaseTracker._compute_maximum_frames_without_update(30, 60.0)
            60
            >>> BaseTracker._compute_maximum_frames_without_update(3, 15.0)
            2
            >>> BaseTracker._compute_maximum_frames_without_update(0, 30.0)
            0
        """
        if lost_track_buffer < 0:
            raise ValueError("lost_track_buffer must be greater than or equal to 0")
        if not math.isfinite(frame_rate) or frame_rate <= 0:
            raise ValueError("frame_rate must be a finite positive value")
        if lost_track_buffer == 0:
            return 0
        scaled = frame_rate / 30.0 * lost_track_buffer
        if not math.isfinite(scaled):
            raise ValueError("Scaled lost_track_buffer overflows: frame_rate / 30.0 * lost_track_buffer must be finite")
        return max(1, math.ceil(scaled))

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Register subclass in the tracker registry if it defines tracker_id.

        Extracts parameter metadata from __init__ at class definition time. Validates search_space (if present) against
        __init__ parameters.
        """
        super().__init_subclass__(**kwargs)

        # Validate search_space keys match __init__ parameters (search_space optional)
        search_space = getattr(cls, "search_space", None)
        if search_space is not None and len(search_space) > 0:
            init_params = {n for n in inspect.signature(cls.__init__).parameters if n != "self"}
            for key, spec in search_space.items():
                _validate_search_space_entry(cls.__name__, key, spec, init_params, _nested_search_fields(cls))

        tracker_id = getattr(cls, "tracker_id", None)
        if tracker_id is not None:
            BaseTracker._registry[tracker_id] = TrackerInfo(
                tracker_class=cls,
                parameters=TrackerParameters(_extract_params_from_init(cls)),
            )

    @classmethod
    def _lookup_tracker(cls, name: str) -> TrackerInfo | None:
        """Look up registered tracker by name.

        Internal method used by CLI for tracker discovery and instantiation.

        Args:
            name: Tracker identifier (e.g., "bytetrack", "sort").

        Returns:
            TrackerInfo containing the tracker class and its parameter
            metadata, or None if no tracker is registered under that name.
        """
        return cls._registry.get(name)

    @classmethod
    def _registered_trackers(cls) -> list[str]:
        """List all registered tracker names.

        Internal method used by CLI for help text and argument validation.

        Returns:
            Alphabetically sorted list of registered tracker identifiers
            (e.g., ``["bytetrack", "ocsort", "sort"]``).
        """
        return sorted(cls._registry.keys())

    _frame_rate: float = 1.0
    _last_timestamp: float | None = None
    _warned_cmc_without_frame: bool = False

    def _validate_settings(self, *, maximum_fused_similarity: float = 1.0) -> None:
        """Check the settings that a tracker's ``__init__`` has stored on the instance.

        All trackers call this from ``__init__``; a setting that a tracker does not have is ignored. A component that
        can never work raises. A number outside its useful range only warns and is still used, because existing code may
        rely on it, for example to switch an association step off.

        Args:
            maximum_fused_similarity: Highest score that the first and the unconfirmed association step can compare
                with their thresholds. Above 1 when appearance is added to the IoU.

        Raises:
            TypeError: If ``state_estimator_class`` cannot be called with a box, an estimator class returns an invalid
                sample estimator, or ``iou`` is not a suitable IoU metric instance.

        Warns:
            FutureWarning: If an estimator class accepts a box but raises when given the constructor sample.
            UserWarning: If a confidence threshold is outside 0 to 1, an IoU threshold is above 1, or
                ``minimum_consecutive_frames`` is below 1.
        """
        # Read as attributes, because a subclass may keep a setting in a property or a slot.
        _check_state_estimator_class(getattr(self, "state_estimator_class"), self._estimator_members)
        _check_iou(getattr(self, "iou"), self._iou_methods)

        # Every condition is written so that NaN fails it too.
        problems = [
            f"{name}={getattr(self, name)!r} should be between 0 and 1, the range of detection confidences"
            for name in _CONFIDENCE_SETTINGS
            if hasattr(self, name) and not 0 <= getattr(self, name) <= 1
        ]
        for name in _IOU_SETTINGS:
            # No lower limit: signed metrics such as GIoU need negative thresholds.
            limit = maximum_fused_similarity if name in _FUSED_IOU_SETTINGS else 1.0
            if hasattr(self, name) and not getattr(self, name) <= limit:
                value = getattr(self, name)
                problems.append(f"{name}={value!r} should be at most {limit:g}, the highest score a match can have")
        if not self.minimum_consecutive_frames >= 1:
            problems.append(f"minimum_consecutive_frames={self.minimum_consecutive_frames!r} should be at least 1")
        if not problems:
            return

        # C-BIoU and user subclasses get here through ``super().__init__()``, so the caller is not at a fixed depth.
        stacklevel = 2
        frame: types.FrameType | None = sys._getframe(1)
        while frame is not None and frame.f_code.co_name == "__init__" and frame.f_locals.get("self") is self:
            stacklevel += 1
            frame = frame.f_back
        for problem in problems:
            warnings.warn(
                f"{type(self).__name__}: {problem}. The value is used as it is.", UserWarning, stacklevel=stacklevel
            )

    def _init_timestamp_state(self, frame_rate: float) -> None:
        """Register reference FPS and reset timestamp bookkeeping.

        Call from ``__init__`` on all concrete trackers.

        Args:
            frame_rate: Reference frames per second for bootstrap elapsed time.
        """
        self._frame_rate = frame_rate
        self._last_timestamp = None

    def _validate_detections(self, detections: sv.Detections) -> None:
        """Reject detections with non-finite boxes before any tracker state changes.

        Concrete trackers call this as the first statement of ``update()``, so a
        failed call leaves tracks, IDs and the timestamp anchor untouched.

        Args:
            detections: Value passed to ``update(detections=...)``.

        Raises:
            ValueError: If ``detections.xyxy`` contains NaN or inf.
        """
        if len(detections) > 0 and not np.isfinite(detections.xyxy).all():
            raise ValueError("detections.xyxy contains non-finite values (NaN or inf)")

    def _warn_if_frame_unused(self, frame: np.ndarray | None) -> None:
        """Emit a UserWarning when a frame is passed to a tracker that ignores it.

        Subclasses that do not perform camera motion compensation should call this
        at the top of their ``update()`` implementation.

        Args:
            frame: Value passed to ``update(frame=...)``.
        """
        if frame is not None:
            warnings.warn(
                f"{type(self).__name__}.update() received a frame argument but does not use it.",
                UserWarning,
                stacklevel=3,
            )

    def _uses_no_frame(self, detections: sv.Detections, timestamp: float | None) -> bool:
        """Return whether ``update()`` returns before camera motion compensation, so a missing frame changes nothing.

        That is an update skipped for its timestamp, or one with neither tracks nor detections. Nothing is changed here.

        Args:
            detections: Value passed to ``update(detections=...)``.
            timestamp: Value passed to ``update(timestamp=...)``.
        """
        if len(self.tracks) == 0 and len(detections) == 0:
            return True
        if timestamp is None:
            return False
        # The same conditions as in `_predict_timing`, which cannot be asked because it advances the last timestamp.
        is_backwards = self._last_timestamp is not None and timestamp < self._last_timestamp
        return is_backwards or not np.isfinite(timestamp)

    def _warn_if_cmc_without_frame(self, frame: np.ndarray | None) -> None:
        """Emit one UserWarning per tracker when camera motion compensation (CMC) is on but gets no frame.

        Trackers with CMC enabled call this directly from ``update()``, before any tracker state changes, unless
        ``_uses_no_frame`` says that the update needs no frame.

        Args:
            frame: Value passed to ``update(frame=...)``.
        """
        if frame is not None or self._warned_cmc_without_frame:
            return
        warnings.warn(
            f"{type(self).__name__} has enable_cmc=True but update() received frame=None; "
            "camera motion compensation is skipped for that step. Pass the current video "
            "frame as update(frame=...), or create the tracker with enable_cmc=False. "
            "This warning is shown once per tracker instance.",
            UserWarning,
            stacklevel=3,
        )
        self._warned_cmc_without_frame = True

    def _predict_timing(self, timestamp: float | None) -> PredictTiming:
        """Build predict timing from an optional timestamp.

        All timestamp ordering checks live here: fixed-rate mode, bootstrap,
        backwards (skip whole update), duplicate (skip predict only), normal gap.
        ``_last_timestamp`` advances only on bootstrap and strictly increasing times.
        """
        if timestamp is None:
            self._last_timestamp = None
            return PredictTiming(frame_step=1.0, elapsed_seconds=None)

        if not np.isfinite(timestamp):
            warnings.warn(
                f"{type(self).__name__}: timestamp {timestamp!r} is not finite; skipping update.",
                UserWarning,
                stacklevel=3,
            )
            return PredictTiming(frame_step=0.0, elapsed_seconds=None, skip_update=True)

        last = self._last_timestamp

        if last is None:
            # Bootstrap: no prior timestamp, so we cannot compute t - t_prev.
            # Use one nominal frame period (1 / frame_rate) so the first Kalman
            # step is frame_step=1.0 — matching fixed-rate behaviour rather than
            # using the absolute timestamp value (e.g. 37.2 s would break tuning).
            self._last_timestamp = timestamp
            elapsed = 1.0 / self._frame_rate
            return PredictTiming(
                frame_step=elapsed * self._frame_rate,
                elapsed_seconds=elapsed,
                frame_rate=self._frame_rate,
            )

        if timestamp < last:
            warnings.warn(
                f"{type(self).__name__}: timestamp {timestamp} is earlier than the "
                f"previous timestamp {last}. Skipping update; pass capture times in "
                "non-decreasing order.",
                UserWarning,
                stacklevel=3,
            )
            return PredictTiming(frame_step=0.0, elapsed_seconds=None, skip_update=True)

        if timestamp == last:
            warnings.warn(
                f"{type(self).__name__}: duplicate timestamp {timestamp}; skipping predict for this step.",
                UserWarning,
                stacklevel=3,
            )
            return PredictTiming(frame_step=0.0, elapsed_seconds=0.0)

        elapsed = timestamp - last
        self._last_timestamp = timestamp
        return PredictTiming(
            frame_step=elapsed * self._frame_rate,
            elapsed_seconds=elapsed,
            frame_rate=self._frame_rate,
        )

    @staticmethod
    def _empty_result(detections: sv.Detections) -> sv.Detections:
        """Return a zero-row result built like a non-empty one, by indexing the input.

        Keeps the input's fields (``data`` keys, ``mask``, ``metadata``) that ``sv.Detections.empty()`` would drop.
        """
        result = cast(sv.Detections, detections[np.array([], dtype=int)])
        if result is detections:
            # supervision 0.28.x/0.29.x return the input itself for an empty index; never write tracker_id onto it.
            result = copy.deepcopy(result)
        result.tracker_id = np.array([], dtype=int)
        return result

    def _detections_for_skipped_update(self, detections: sv.Detections) -> sv.Detections:
        """Return detections unchanged except tracker_id=-1; do not mutate tracks."""
        if len(detections) == 0:
            return self._empty_result(detections)
        result = cast(sv.Detections, detections[:])
        result.tracker_id = np.full(len(result), -1, dtype=int)
        return result

    def _predict_tracklets(
        self,
        tracklets: Sequence[BaseTracklet],
        timing: PredictTiming,
        *,
        return_predictions: bool = False,
    ) -> dict[BaseTracklet, np.ndarray]:
        """Predict all tracklets and optionally return states keyed by object identity.

        Args:
            tracklets: Tracklets to advance one predict step.
            timing: Predict-step timing; ``timing.skip_predict`` short-circuits
                to a no-op when the timestamp did not advance.
            return_predictions: When ``True``, return each tracklet's predicted
                bounding box keyed by the tracklet object itself. When
                ``False``, predict in place and discard the results.

        Returns:
            A dict mapping each tracklet object to its predicted bounding box
            when ``return_predictions`` is ``True`` and the predict step ran.
            The dict holds a strong reference to every key, so entries stay
            valid regardless of what the caller does with ``tracklets``
            afterwards. Returns ``{}`` on three distinct paths — a skipped
            predict step (``timing.skip_predict``), ``return_predictions=False``,
            or an empty ``tracklets`` argument — so callers should not infer
            "predict was skipped" from an empty dict alone; check
            ``timing.skip_predict`` directly for that.
        """
        if timing.skip_predict:
            return {}
        if return_predictions:
            return {tracklet: tracklet.predict(timing) for tracklet in tracklets}
        for tracklet in tracklets:
            tracklet.predict(timing)
        return {}

    def _lost_track_time_budget(
        self,
        timing: PredictTiming,
        seconds_budget: float | None,
    ) -> float | None:
        """Return the seconds lost-track budget when timestamps are in use."""
        return seconds_budget if timing.uses_elapsed_time else None

    def _prune_lost_tracks(self, timing: PredictTiming) -> None:
        """Remove tracks that exceed their lost-track budget (ghost-ID prevention).

        Applies a budget-only filter so immature tracks stay alive for matching. Call after ``_predict_tracklets`` and
        before association.

        At fixed frame rate (no timestamps) this is a no-op — the frame-count budget is enforced post-association,
        preserving the last-frame re-association opportunity that the original trackers relied on.  In variable-FPS mode
        the time budget can differ from the frame budget, so expired-by-time tracks are removed here before they can be
        matched and revived with a stale ID.

        When the configured budget is shorter than one nominal frame period, a track matched before the current
        prediction gets 1.5 nominal periods to associate. Tracks that have already missed a prediction step keep the
        configured budget. Clock slack is added on top, but the total stays below two nominal periods, so with exact
        timestamps one skipped frame expires the track also at high frame rates. The slack covers the float rounding of
        the timestamps, so a gap of exactly 1.5 periods keeps the track. Just above 500 FPS the limit stays one float
        step of the timestamp (0.24 us for Unix time) below 3 ms, so that a skipped frame which reads 3 ms expires the
        track. Where 1.5 periods are within a few float steps of 3 ms, a gap of 1.5 periods can then expire it too. The
        same happens at hundreds of thousands of FPS on a Unix clock, where a period is only a few float steps long.

        With timestamps rounded to whole milliseconds, this holds up to about 666 FPS, with exceptions near 500 FPS:
        frame times that start on a half millisecond can read 3 ms for one frame and for two, and just above 500 FPS on
        large clocks such as Unix time a track seen on every frame can rarely expire. Above 666 FPS, one frame and two
        frames can often read the same (2 ms for both at 800 FPS). In these cases a track can keep its ID after a
        skipped frame. At about 1000 FPS and from about 2000 FPS, a rounded gap can also exceed the limit for a track
        seen on every frame. Pass timestamps with a finer resolution at such rates.
        """
        budget = self._lost_track_time_budget(timing, self.maximum_time_without_update)
        if budget is None:
            return
        nominal_period = 1.0 / self._frame_rate
        relax_active_tracks = budget < nominal_period and not timing.skip_predict
        # Two timestamps, their difference and the period are each rounded, so a gap of 1.5 periods can read almost
        # four float steps longer than that. A gap of two periods can read one step shorter, and the limit includes its
        # own value, so stay two steps below two periods.
        timestamp_resolution = math.ulp(self._last_timestamp or 0.0)
        rounding_slack = min(4.0 * timestamp_resolution, max(0.5 * nominal_period - 2.0 * timestamp_resolution, 0.0))
        one_and_a_half_periods = 1.5 * nominal_period + rounding_slack
        # Above about 500 FPS the slack alone is longer than half a period. The floor of 1.5 periods keeps the
        # limit above one period when a period is shorter than the float tolerance.
        active_limit = min(
            1.5 * nominal_period + _LOST_TRACK_BUDGET_TOLERANCE_SECONDS,
            max(2.0 * nominal_period - _TIMESTAMP_FLOAT_TOLERANCE_SECONDS, one_and_a_half_periods),
        )
        # On a millisecond clock, rounding moves a gap by up to 1 ms. When the longest reading of one frame is still
        # shorter than the shortest reading of two frames, stay below the latter so a skipped frame expires the track.
        period_ms = nominal_period / _TIMESTAMP_ROUNDING_TOLERANCE_SECONDS
        # An extreme positive frame rate overflows the millisecond period to infinity; rounding is irrelevant there.
        if math.isfinite(2.0 * period_ms) and math.floor(period_ms + 1.0) < math.ceil(2.0 * period_ms - 1.0):
            shortest_two_frames = math.ceil(2.0 * period_ms - 1.0) * _TIMESTAMP_ROUNDING_TOLERANCE_SECONDS
            below_two_frames = shortest_two_frames - _TIMESTAMP_FLOAT_TOLERANCE_SECONDS
            # Just below 2 ms per period the cap can fall a little under 1.5 periods; keep that minimum, but not where
            # 1.5 periods and two frames differ by less than the timestamps resolve (0.24 us for Unix time).
            minimum_limit = min(one_and_a_half_periods, shortest_two_frames - timestamp_resolution)
            active_limit = max(min(active_limit, below_two_frames), minimum_limit)

        def is_within_budget(tracklet: BaseTracklet) -> bool:
            if relax_active_tracks and tracklet.time_since_update == 1:
                return tracklet.time_since_update_seconds <= active_limit
            return BaseTracklet.within_lost_track_budget(
                tracklet,
                maximum_frames_without_update=self.maximum_frames_without_update,
                maximum_time_without_update=budget,
            )

        self.tracks = [t for t in self.tracks if is_within_budget(t)]

    @abstractmethod
    def update(
        self,
        detections: sv.Detections,
        frame: np.ndarray | None = None,
        timestamp: float | None = None,
    ) -> sv.Detections:
        """Process new detections and assign track IDs.

        Matches incoming detections to existing tracks, creates new tracks
        for unmatched detections, and handles track lifecycle management.

        Args:
            detections: Current frame detections with xyxy, confidence, class_id.
            frame: Current video frame of shape ``(H, W, 3)``, or ``None``. Use
                BGR, except for a ``McByteTracker`` created with a mask manager,
                which needs RGB. Used by camera motion compensation, BoT-SORT Re-ID
                (which requires it) and the McByte mask pipeline.
            timestamp: Absolute time of the current frame in seconds, or
                ``None`` for fixed-rate mode (``frame_step = 1.0`` per call).
                Must be non-negative. When provided, elapsed seconds are
                converted to Kalman frame units via ``* frame_rate``; pruning
                uses seconds directly. Must be non-decreasing in capture time.
                Passing ``None`` resets the internal timestamp anchor so the
                next timestamped call is treated as a fresh bootstrap.

        Returns:
            sv.Detections enriched with tracker_id assigned for each
            detection box. Rows are rows of the input, so they keep its
            fields (``class_id``, ``mask``, ``data``, ``metadata``), also when
            the result is empty. When the update is skipped (backwards or
            non-finite timestamp), all ``tracker_id`` values are ``-1``.

        Raises:
            ValueError: If ``detections.xyxy`` contains NaN or inf. The check runs
                before any tracker state is advanced, so a failed call leaves the
                tracker unchanged.

        Warns:
            UserWarning: If ``timestamp`` is earlier than the previous call
                (backwards order); the whole update is skipped and all output
                IDs are ``-1``. If ``timestamp`` equals the previous call
                (duplicate); predict is skipped but association still runs on
                the last state (``elapsed_seconds = 0.0``).

        Note:
            Mixing timestamped and non-timestamped calls in the same session is
            unsupported. Calling ``update(detections)`` (no timestamp) resets
            ``_last_timestamp`` to ``None``; the next timestamped call is then
            treated as a fresh bootstrap (``frame_step = 1 / frame_rate``) rather
            than measuring the real gap from the previous call. If you switch from
            ``update(d, timestamp=t)`` to ``update(d)`` and then back to
            ``update(d, timestamp=t2)``, the elapsed gap ``t2 - t`` is silently
            discarded and the Kalman step is reset to one nominal frame.
        """
        pass

    @abstractmethod
    def reset(self) -> None:
        """Clear all internal tracking state.

        Call between videos or when tracking should restart from scratch.
        """
        pass

    def _reset_id_allocator(self) -> None:
        """Restart this tracker instance's ID allocation from zero."""
        self._next_track_id = 0

    def _allocate_tracker_id(self) -> int:
        """Return the next tracker ID (zero-indexed) and advance the internal counter."""
        next_track_id = self._next_track_id
        self._next_track_id = next_track_id + 1
        return next_track_id

    @property
    def tracked_objects(self) -> sv.Detections:
        """All confirmed alive tracks with Kalman-predicted bounding boxes.

        Exposes every confirmed track (tracker_id != -1) that the tracker
        still considers alive after the most recent `update()` call, including
        tracks not matched to a detection on the current frame (e.g.
        temporarily occluded or missed by the detector). Tracks are dropped
        once the time since the last matching detection exceeds
        `lost_track_buffer` (scaled by `frame_rate`).

        Crossed or coincident predicted edges are returned with a small positive span near the predicted centre.
        The span targets 0.001 px and can vary with float32 rounding.

        Unlike the `update()` return value, the result omits `confidence` and
        `class_id` (both remain `None`). Kalman-predicted boxes have no
        associated detection score or class label.

        Note:
            `sv.BoxAnnotator`, `sv.LabelAnnotator` and other supervision
            annotators color by `class_id` by default and raise `ValueError` on
            this result. Create them with
            `color_lookup=sv.ColorLookup.TRACK`.

        Returns:
            sv.Detections with Kalman-predicted xyxy and tracker_id for each
            confirmed alive track. Returns an empty sv.Detections (with an
            empty int tracker_id array) when no confirmed tracks are alive.
            The exact set depends on each tracker's pruning logic.

        Raises:
            AttributeError: If a `BaseTracker` subclass does not initialise
                `self.tracks` as a list of objects satisfying
                `TrackletProtocol` in `__init__`.
        """
        tracklets = [t for t in self.tracks if t.tracker_id != -1]
        xyxy = (
            np.array([t.get_state_bbox() for t in tracklets], dtype=np.float32)
            if tracklets
            else np.empty((0, 4), dtype=np.float32)
        )
        lower, upper = xyxy[:, :2], xyxy[:, 2:]
        crossed = upper <= lower
        if crossed.any():
            # Add in float64 so even the sum of two finite float32 limits stays finite.
            centre = (lower[crossed].astype(np.float64) + upper[crossed]) / 2
            repaired_lower = (centre - 5e-4).astype(np.float32)
            repaired_upper = (centre + 5e-4).astype(np.float32)

            # When the offsets round to the same edge, one step toward zero stays finite at either limit.
            collapsed = repaired_lower == repaired_upper
            edge = repaired_lower[collapsed]
            neighbour = np.nextafter(edge, np.float32(0))
            repaired_lower[collapsed] = np.minimum(edge, neighbour)
            repaired_upper[collapsed] = np.maximum(edge, neighbour)
            lower[crossed] = repaired_lower
            upper[crossed] = repaired_upper
        tracker_ids = np.array([t.tracker_id for t in tracklets], dtype=int)
        result = sv.Detections(xyxy=xyxy)
        result.tracker_id = tracker_ids
        return result
