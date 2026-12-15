# Security Policy

## Before you load a model

The trained model in `models/` is a [joblib](https://joblib.readthedocs.io/) file, which is a Python pickle. Loading a pickle can execute arbitrary code, so only load model files that you trained yourself or that come from this repository. Never load one from a source you do not trust.

## Supported versions

Only the latest commit on `main` is maintained.

## Reporting a vulnerability

Please do not open a public issue. Use **Security > Report a vulnerability** on this repository's page to report it privately. I will respond as soon as I can.
