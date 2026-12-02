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
   with a provenance attestation. It runs on `ubuntu-latest` today; see the next section.
5. Check `pip install authfi==1.2.3` from a clean machine.

If the build job fails, fix `main` and tag the next patch version. Do not move a tag.

## Self-hosted runners

What PyPI and the publish action document (checked 2 Dec 2026):

- PyPI's trusted-publisher pages (security model, using a publisher, troubleshooting, producing attestations) say
  nothing about self-hosted runners. Trusted publishing is defined by the workflow's OIDC identity (owner,
  repository, workflow file, environment), not by the machine that runs it.
- `pypa/gh-action-pypi-publish` says: "Self-hosted runners are best effort, provided no other unsupported things
  influence them." and "We are unable to test this in CI and they may break." It is docker-based, so the runner must be
  GNU/Linux with Docker.
- Nothing documented says attestations are lost on a self-hosted runner. Attestations are signed with the same
  OIDC identity, so we expect them to work, but that is an inference and has not been tried.

So the documented cost of moving `publish` to a self-hosted runner is support, not a feature: it needs Linux with
Docker, and a break would be ours to fix. Rehearse once on TestPyPI before relying on it. The `build` job already
needs no publishing permission and can run on any runner. The CTO decides the runner.
