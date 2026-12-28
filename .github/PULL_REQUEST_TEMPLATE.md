<!--
Thanks for contributing to Trackers! Target the `develop` branch.
Delete any section that does not apply: a one-line docs fix needs only a summary.
Full guidelines: https://github.com/roboflow/trackers/blob/develop/.github/CONTRIBUTING.md
-->

## Summary

<!-- What is broken or missing, and what does this PR do about it? For a bug fix, include a minimal repro or the exact error. -->

<!-- Closes #(issue) -->

## Changes

<!-- What changed, if the summary does not already say it. Note anything deliberately left out of scope. -->

## Verification

<!--
Commands you ran and their results, for example:
  uv run pytest -m "not integration"  # N passed
  pre-commit run --all-files          # passed
For a bug fix, say which new test fails on `develop` and passes here.
Say what you could NOT verify (no GPU, integration tests not run, ...).
-->

## Impact on tracking results

<!--
Only if this can change track IDs, boxes, metrics or speed. Give the dataset and split, the detections used,
the command, and before/after numbers. Delete this section otherwise.
-->

## Checklist

- [ ] Tests added or updated, and the unit test suite passes locally
- [ ] Docstrings and docs updated for new or changed public API
- [ ] `CHANGELOG.md` entry under `[Unreleased]` (not needed for changes users cannot notice)
- [ ] New algorithm code is a [clean room](https://github.com/roboflow/trackers/blob/develop/.github/CONTRIBUTING.md#clean-room-requirements) implementation: no GPL, AGPL or otherwise restricted source was copied, adapted or consulted, by me or by an AI assistant

## Additional notes

<!-- Judgment calls, alternatives you rejected, follow-up work. If an AI assistant wrote a substantial part, say so. -->
