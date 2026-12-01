# Releasing

A release is a version tag on `main`. The tag is the version: `v1.2.3` publishes `1.2.3` and nothing else.
A version on PyPI can never be replaced or reused, so everything below happens before the tag.

## Before the tag

1. `CHANGELOG.md` has a `## [1.2.3]` section, and `pyproject.toml`/`src/authfi/_version.py` say `1.2.3`.
2. `main` is green: every check of the Pipeline has finished and passed.
3. Verify the package from the repository root:

   ```
   uv build --sdist --wheel --out-dir dist
   uvx twine@7.0.0 check --strict dist/*
   uv venv /tmp/clean && uv pip install --python /tmp/clean/bin/python dist/*.whl
   cd / && /tmp/clean/bin/python -c "import authfi; from authfi._version import __version__; print(__version__)"
   ```

## Publish (the CTO)

1. On pypi.org the trusted publisher for the project `authfi` names: owner `authfi`, repository
   `authfi-python-sdk`, workflow `release.yml`, environment `pypi`. There is no API token anywhere.
2. Tag the release commit on `main` and push the tag:

   ```
   git tag -a v1.2.3 -m "authfi 1.2.3"
   git push origin v1.2.3
   ```

3. The `Release` workflow builds without the publishing permission, refuses a tag that is not a version on `main`
   or has no changelog section, runs the tests, builds, checks with `twine check --strict`, installs the wheel in a
   clean environment, and uploads `dist/`.
4. The `publish` job waits for a reviewer to approve the `pypi` environment, then publishes through OpenID Connect
   with a provenance attestation. It runs on a GitHub-hosted runner on purpose: attestations are produced only there.
5. Check `pip install authfi==1.2.3` from a clean machine.

If the build job fails, fix `main` and tag the next patch version. Do not move a tag.
