# Security Policy

## Supported Versions

Security fixes are provided for the latest stable release. Fixes for older versions are at the maintainers' discretion.

## Reporting a Vulnerability

**Do not open a public GitHub issue or pull request for a security vulnerability.** Report it privately to **security@roboflow.com** and include, where available:

- a description of the vulnerability and its impact
- steps to reproduce it, or a proof of concept
- affected versions and environment details

## Using Trackers Safely

- **Model weights**: PyTorch checkpoints can execute code when loaded, because many are based on pickle. Load Re-ID, SAM and Cutie weights only from sources you trust.
- **Input files**: be careful with videos, stream URLs, dataset archives and MOT files from untrusted sources, and limit the resources available to the process.
- **Dependencies**: keep `trackers` and its optional extras up to date, and install them in an isolated environment.
