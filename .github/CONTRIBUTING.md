# Contributing to Trackers

Thank you for your interest in contributing to the Trackers library! Your help—whether it’s fixing bugs, improving documentation, or adding new algorithms—is essential to the success of the project. We’re building this library with the goal of making state-of-the-art object tracking accessible under a fully open license.

Please read and follow our [Code of Conduct](CODE_OF_CONDUCT.md).

## Table of Contents

1. [How to Contribute](#how-to-contribute)
2. [Branching Strategy](#branching-strategy)
3. [Releasing](#releasing)
4. [Running Tests](#running-tests)
5. [Writing Tests](#writing-tests)
6. [Code Style and Quality](#code-style-and-quality)
7. [Google-Style Docstrings and Type Hints](#google-style-docstrings-and-type-hints)
8. [Deprecation Policy](#deprecation-policy)
9. [Documentation and Changelog](#documentation-and-changelog)
10. [Adding a New Tracker](#adding-a-new-tracker)
11. [Clean Room Requirements](#clean-room-requirements)
12. [AI-Assisted Contributions](#ai-assisted-contributions)
13. [CLA Signing](#cla-signing)
14. [Reporting Bugs](#reporting-bugs)
15. [License](#license)

## How to Contribute

Contributions come in many forms: improving features, fixing bugs, suggesting ideas, improving documentation, or adding new tracking methods. For a new tracker or a larger feature, [open an issue](https://github.com/roboflow/trackers/issues/new/choose) first, so the approach can be agreed before you write the code.

1. **Fork** the repository into your **personal** GitHub account. GitHub does not let maintainers push to a pull request branch in an organization-owned fork, so we could not fix a small issue or rebase for you.

2. **Clone and install.** Install [`uv`](https://docs.astral.sh/uv/getting-started/installation/), then:

    ```bash
    git clone https://github.com/YOUR_USERNAME/trackers.git
    cd trackers
    git remote add upstream https://github.com/roboflow/trackers.git
    git fetch upstream
    uv sync --frozen --group dev --extra tune
    uv run pre-commit install
    ```

    The `docformatter` hook runs on Python 3.11, whichever version you develop with. If pre-commit cannot find `python3.11`, run `uv python install 3.11`.

3. **Create a branch** from `upstream/develop`, with a prefix that describes the change: `feat/`, `fix/`, `docs/`, `refactor/`, `perf/`, `test/` or `chore/`.

    ```bash
    git checkout -b fix/short-description upstream/develop
    ```

4. **Make the change.** Keep it to one focused topic, and leave unrelated code alone. For a bug, write a failing test first, then the smallest fix that makes it pass.

5. **Check it** locally:

    ```bash
    uv run pytest -m "not integration"
    uv run pre-commit run --all-files
    ```

6. **Commit and push.** Stage the files you changed by name. Use a [conventional commit](https://www.conventionalcommits.org/) message, `type(scope): description`, where the type matches the branch prefix and the scope is the area you touched:

    ```bash
    git add src/trackers/io/mot.py tests/io/test_mot.py
    git commit -m "fix(io): reject non-finite frame numbers in MOT loaders"
    git push -u origin fix/short-description
    ```

7. **Open a pull request** against `develop` and fill in the template. Give the title the same `type(scope): description` form. Keep **Allow edits by maintainers** enabled, and [sign the CLA](#cla-signing) when the bot asks.

Before a pull request can be merged, all CI checks must pass and a maintainer must review it. Intermediate commits may have failing tests; the final commit may not.

## Branching Strategy

We use a structured branching model to manage development and releases:

| Branch           | Purpose                                                                     |
| ---------------- | --------------------------------------------------------------------------- |
| `develop`        | Default branch for ongoing development. All feature PRs target this branch. |
| `release/stable` | Always reflects the latest stable release.                                  |
| `release/X.Y.Z`  | Short-lived branches for preparing bugfix releases.                         |

## Releasing

**Feature Releases (e.g., 2.3.0)**

When ready to release a new feature version:

1. Ensure `develop` is stable and all CI passes

2. Hard reset `release/stable` to `develop` HEAD:

    ```bash
    git checkout release/stable
    git reset --hard origin/develop
    git push --force origin release/stable
    ```

3. Tag the release and push

**Bugfix Releases (e.g., 2.2.1)**

When releasing a patch with only specific fixes:

1. Create a release branch from `release/stable`:

    ```bash
    git checkout release/stable
    git checkout -b release/2.2.1
    ```

2. Cherry-pick the specific fix commits from `develop`

3. Open a PR from `release/2.2.1` to `release/stable`

4. Use **rebase merge** (not squash) to preserve individual commits

5. Tag the release and delete the temporary branch

## Running Tests

The setup above installs what the unit test job in CI uses. Re-run the `uv sync` command after pulling changes.

1. **Unit tests**, including doctests. This is what CI runs on Linux, Windows and macOS for every supported Python version:

    ```bash
    uv run pytest -m "not integration"
    ```

2. **Doctests** from docstrings only:

    ```bash
    uv run pytest --doctest-modules src/trackers/ --ignore=tests/
    ```

3. **Integration tests** validate eval parity and tracker correctness against TrackEval on real MOT datasets (~50MB download). They also run a real Re-ID model, which needs the `reid` extra:

    ```bash
    uv sync --frozen --group dev --extra tune --extra reid
    uv run pytest -m integration
    ```

A plain `uv run pytest` runs both unit and integration tests.

## Writing Tests

- Tests mirror the package: code in `src/trackers/io/` is tested in `tests/io/`. Tests of the docs site, such as its build hooks, the command builder and the API pages, live in `docs/_tests/`.
- A bug fix needs a test that fails without the fix. A feature needs tests for its main use and its edge cases, such as empty detections, a single detection, and values equal to a threshold.
- Add a test only when it can fail on its own. Assert the values that matter, such as IDs and boxes, and not only shapes or that nothing was raised.
- Give each test one setup, one action and one group of assertions. Group related tests in a class.
- Before writing a new test, look for one of the same behavior to extend. Tests that differ only in inputs and expected values belong in one `@pytest.mark.parametrize`, not in a loop inside the test. Name unclear cases with `pytest.param(..., id="descriptive-name")` instead of a separate `ids` list.
- Behavior that trackers share is tested once in `tests/core/test_trackers.py`, parametrized over the tracker IDs in `tests/core/shared_ids.py`. McByte is not in that list; tests that also apply to it add `"mcbyte"`.
- In new tests, add a one-line docstring that says the scenario and the expected outcome.
- Keep unit tests offline. Mark a test that downloads data or weights with `@pytest.mark.integration`.

## Code Style and Quality

[pre-commit](https://pre-commit.com/) runs formatting, linting, type, spelling and license-header checks with the same settings as CI:

```bash
uv run pre-commit run --all-files
```

Some hooks fix files in place. Review the changes, stage them and run it again until it passes. The hooks are defined in [`.pre-commit-config.yaml`](../.pre-commit-config.yaml) and configured in [`pyproject.toml`](../pyproject.toml).

Beyond what the hooks check:

- Follow existing patterns, and search for an existing helper before adding one. Prefer a little visible duplication to an abstraction that only adds indirection.
- Prefer vectorized NumPy operations to Python loops over boxes in per-frame code, and avoid needless array copies.
- The base install must work without the optional extras. Import optional dependencies such as `torch`, `optuna` or `reid` inside the code that needs them, so that `import trackers` never requires them.
- Comments explain why the code is there, not what the next line does.
- Validate file paths, URLs, archives and annotation files that come from outside, and load PyTorch checkpoints with `weights_only=True`. Never commit credentials.

### Naming: No Math Notation

Name matrices, vectors and other arrays after what they hold, not after their symbol in the paper. In new and changed code, do not name their variables, arguments or attributes with single letters, capital letters or symbol combinations such as `H`, `P`, `Q`, `R`, `K`, `X` or `I_KH`. Use `snake_case` words, with the `_mtx` suffix where it helps to say that a value is a matrix. No hook checks this, so check it in review.

Examples from this codebase:

| Avoid               | Use                 | Where the good name is used                |
| ------------------- | ------------------- | ------------------------------------------ |
| `H` (camera motion) | `affine_mtx`        | `apply_cmc` in `core/botsort/tracklet.py`  |
| `H` (measurement)   | `observation_mtx`   | `KalmanFilter` in `utils/kalman_filter.py` |
| `F`                 | `transition_mtx`    | `KalmanFilter`                             |
| `P`                 | `state_covariance`  | `KalmanFilter`                             |
| `Q`                 | `process_noise`     | `KalmanFilter`                             |
| `R`                 | `measurement_noise` | `KalmanFilter`                             |
| `K`                 | `kalman_gain`       | `KalmanFilter`                             |
| `PHT`               | `cov_times_obs_t`   | `KalmanFilter.update_batch`                |
| `H, W`              | `gray_h, gray_w`    | `utils/cmc.py`                             |

One symbol often means two things: `H` is the measurement matrix in Kalman filter papers, the camera-motion transform in the CMC code and the image height in `utils/cmc.py`. A descriptive name removes the guesswork.

```python
# Avoid
PHT = self.state_covariance @ self.observation_mtx.T
self.innovation_cov = self.observation_mtx @ PHT + self.measurement_noise
self.kalman_gain = PHT @ np.linalg.inv(self.innovation_cov)

# Use
cov_times_obs_t = self.state_covariance @ self.observation_mtx.T
self.innovation_cov = self.observation_mtx @ cov_times_obs_t + self.measurement_noise
self.kalman_gain = cov_times_obs_t @ np.linalg.inv(self.innovation_cov)
```

Still fine:

- Paper symbols in comments and docstrings, next to the descriptive name, such as "process-noise covariance (Q)".
- Loop indices `i`, `j`, `k`, box scalars `x`, `y`, `w`, `h`, `x1`, `y2`, and established names such as `dim_x`, `dim_z` and `xyxy`.

Renaming a public argument, attribute or method follows the [Deprecation Policy](#deprecation-policy).

## Google-Style Docstrings and Type Hints

New functions and classes need [Google-style docstrings](https://google.github.io/styleguide/pyguide.html) and type hints for all parameters and return values. Types belong in the signature, so do not repeat them in the docstring:

```python
import math


def scale_buffer(lost_track_buffer: int, frame_rate: float = 30.0) -> int:
    """Scale a lost-track buffer to the actual frame rate.

    Args:
        lost_track_buffer: Buffer length in frames at 30 FPS.
        frame_rate: Actual video frame rate.

    Returns:
        Buffer length in frames at `frame_rate`, rounded up.

    Raises:
        ValueError: If `frame_rate` is not positive.

    Examples:
        >>> scale_buffer(30, frame_rate=60.0)
        60
        >>> scale_buffer(3, frame_rate=15.0)
        2
    """
    if frame_rate <= 0:
        raise ValueError("frame_rate must be positive")
    return math.ceil(frame_rate / 30.0 * lost_track_buffer)
```

Lines that start with `>>>` run as part of the test suite. They must work on a base install, without network access, and give the same output on every platform.

## Deprecation Policy

The names exported from [`src/trackers/__init__.py`](../src/trackers/__init__.py), their parameters, and the `trackers` command line are public API. Do not break code that works on the last release without a deprecation period. The exception is behavior that was wrong, shown by a reproducer on the last release; explain it in the pull request and the changelog.

- Use [pyDeprecate](https://github.com/Borda/pyDeprecate) (`from deprecate import deprecated, deprecated_class`), and always state both `deprecated_in` and `remove_in`.
- Keep the old usage working for at least three minor releases: deprecated in `2.7.0`, removed in `2.10.0` at the earliest. Changes that affect many users, such as moved modules, wait for the next major release.
- Test that the old usage still gives the right result, and add a `_Deprecated:_` changelog entry.

## Documentation and Changelog

Preview the documentation at `http://127.0.0.1:8000`:

```bash
uv sync --frozen --group dev --group docs --extra tune
uv run mkdocs serve
```

- Document new public functions and classes in `docs/api/`, and list new pages in the `nav` section of `mkdocs.yml`.
- Benchmark numbers are copied by hand into several pages. Before you change one, read [`docs/AGENTS.md`](../docs/AGENTS.md), which lists every copy.
- Add an entry under `## [Unreleased]` in [`CHANGELOG.md`](../CHANGELOG.md) for every change that users can notice, in the format described at the top of that file, and link your pull request. Refactoring, tests, formatting and small documentation fixes need no entry.

## Adding a New Tracker

1. Open an issue with the paper, the license of any reference implementation, and the results you expect. Wait for a maintainer to agree on the approach.
2. Implement it under the [clean room requirements](#clean-room-requirements) in `src/trackers/core/<name>/`, as a subclass of `BaseTracker` with a unique `tracker_id`. Defining `tracker_id` registers the tracker with the CLI, which builds its options from the type hints and docstring of `__init__`. Define `search_space` to support tuning.
3. Export the class from `src/trackers/__init__.py`, which also makes sure it is registered when the package is imported.
4. Add its ID to `tests/core/shared_ids.py` so the shared tracker tests cover it, and add tests for what is specific to it.
5. Add a page in `docs/trackers/`, an entry in `docs/api/trackers.md` and the `mkdocs.yml` navigation. Add its ID and defaults to `docs/javascripts/command_builder.json`, which the command builder on the Track Objects page reads.
6. Report HOTA, IDF1 and MOTA on a public benchmark following the [methodology](../docs/evaluations/methodology.md), with the commands to reproduce them.

## Clean Room Requirements

Trackers package is developed under the Apache 2.0 license, which allows for wide adoption, commercial use, and integration with other open-source tools. However, many object tracking methods released alongside academic papers are published under more restrictive licenses (GPL, AGPL, etc.), which limit redistribution or usage in commercial contexts.

To ensure Trackers remains fully open and legally safe to use:

- All algorithms must be clean room re-implementations, meaning they are developed from scratch without referencing restricted source code.
- You must not copy, adapt, or even consult source code under restrictive licenses.

You can use the following as reference:

- The original academic papers that describe the algorithm.
- Existing implementations released under permissive open-source licenses (Apache 2.0, MIT, BSD, etc.).

The same rules apply to code written with an AI assistant: do not give it restricted source as context, and do not ask it to reproduce a restricted implementation. In the pull request, name the paper and any permissively licensed code you used as a reference.

If in doubt about whether a license is compatible, please ask before proceeding. By contributing to this project and signing the CLA, you confirm that your work complies with these guidelines and that you understand the importance of maintaining a clean licensing chain.

## AI-Assisted Contributions

AI coding assistants are welcome, as long as you understand, have tested and can maintain what you submit. You are responsible for every line, whoever or whatever wrote it.

- Make sure the assistant reads [`AGENTS.md`](../AGENTS.md). Claude Code loads it through `CLAUDE.md`; point other tools at it if they do not load it on their own.
- Run the checks yourself instead of relying on the assistant's report.
- Read the full diff before you commit, and remove unrelated edits, invented APIs and comments that only narrate the change.
- Say in the pull request if an assistant wrote a substantial part.
- Ask an assistant to review your change with the [code-review skill](skills/code-review/SKILL.md) before you open the pull request. Maintainers still review every pull request.

## CLA Signing

Every contributor must sign the Contributor License Agreement (CLA), which confirms that your contributions are properly licensed under our Apache 2.0 License. When you open your first pull request, the CLA assistant bot comments with a link; follow it to sign. If the check stays pending after you have signed, use the recheck link in the same comment. We cannot merge a pull request until the CLA is signed.

## Reporting Bugs

Use the [bug report form](https://github.com/roboflow/trackers/issues/new/choose) and include a minimal reproducible example. A few hand-written boxes are usually enough to show a tracking bug, and are much easier to work with than a video and a model. Ask usage questions in [Discussions](https://github.com/roboflow/trackers/discussions).

Do not report security vulnerabilities in a public issue. Follow the [security policy](SECURITY.md) instead.

## License

By contributing to Trackers, you agree that your contributions will be licensed under the Apache 2.0 License as specified in our [LICENSE](../LICENSE) file.

Thank you for helping us build a reliable, open-source tracking library. We’re excited to collaborate with you!
