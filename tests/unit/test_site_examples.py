"""The samples authfi.io shows (examples/site): each file runs as written, against the real framework.

Only AuthFI is a stand-in (tests.fake_gateway). The framework, its model class and its MCP client are the
installed ones. The model asks for a tool a person must approve, so each run proves the model, the tool, the
wait for the decision and the steps. A sample whose framework is not installed here is skipped: CrewAI cannot
share an environment with the others, and the crewai job runs it.

authfi.io shows the lines between ``site:begin`` and ``site:end``, cut from a copy of each file that it holds byte
for byte with its sha256, so a changed sample is changed there too.
"""

from __future__ import annotations

import os
import subprocess
import sys
import threading
from collections.abc import Iterator
from pathlib import Path

import pytest

from authfi import AgentKey
from tests.fake_gateway import STEP_UP, FakeGateway

SITE = Path(__file__).parents[2] / "examples" / "site"

#: Each sample, the framework module it needs, and the agent's job name as the framework knows it.
SAMPLES = [
    ("claims_intake", "langgraph", "claims-intake"),
    ("meeting_notes", "langchain.agents", "meeting-notes"),
    ("market_brief", "crewai", "market-brief"),
    ("ticket_router", "agents", "ticket-router"),
    ("code_reviewer", "claude_agent_sdk", "code-reviewer"),
    ("trip_planner", "google.adk", "trip_planner"),
    ("handbook_search", "llama_index.core", "handbook-search"),
    ("invoice_reader", "pydantic_ai", "invoice-reader"),
]


@pytest.fixture
def fake() -> Iterator[FakeGateway]:
    with FakeGateway(approvals_readable=True) as gateway:
        yield gateway


def _approve_everything(fake: FakeGateway, done: threading.Event) -> None:
    """The person in AuthFI: approve whatever waits."""
    while not done.wait(0.2):
        for approval_id in fake.pending():
            fake.decide(approval_id, "approved")


def test_every_sample_file_has_a_case() -> None:
    assert sorted(path.stem for path in SITE.glob("*.py")) == sorted(name for name, _, _ in SAMPLES)


def test_no_line_of_a_sample_is_too_long_for_a_phone() -> None:
    long = [f"{p.name}: {line}" for p in SITE.glob("*.py") for line in p.read_text().splitlines() if len(line) > 62]
    assert long == []


@pytest.mark.parametrize(("sample", "framework", "job"), SAMPLES, ids=[s[0] for s in SAMPLES])
def test_the_sample_runs_as_written(fake: FakeGateway, tmp_path: Path, sample: str, framework: str, job: str) -> None:
    pytest.importorskip(framework)
    pytest.importorskip("opentelemetry.exporter.otlp.proto.http")
    key = tmp_path / "agent.key"
    AgentKey.generate(kid="k1").write(key)
    tool = f"mcp__authfi__{STEP_UP}" if sample == "code_reviewer" else STEP_UP
    fake.model_script += [
        [{"type": "tool_use", "name": tool, "input": {"repoName": "pallets/flask"}}],
        [{"type": "text", "text": "All done."}],
    ]
    env = {k: v for k, v in os.environ.items() if not k.startswith(("AUTHFI_", "ANTHROPIC_", "OPENAI_"))}
    env.update(
        AUTHFI_ISSUER=fake.issuer,
        AUTHFI_AGENT_ID="agt_site1",
        AUTHFI_AGENT_KEY_FILE=str(key),
        AUTHFI_AGENT_KID="k1",
        CREWAI_DISABLE_TELEMETRY="true",
        CREWAI_TRACING_ENABLED="false",
    )

    done = threading.Event()
    person = threading.Thread(target=_approve_everything, args=(fake, done), daemon=True)
    person.start()
    try:
        ran = subprocess.run(  # noqa: S603 - this interpreter, on a file of this repository
            [sys.executable, str(SITE / f"{sample}.py")],
            cwd=tmp_path,
            env=env,
            capture_output=True,
            text=True,
            timeout=180,
            check=False,
        )
    finally:
        done.set()
        person.join()

    said = ran.stdout[-4000:] + ran.stderr[-4000:]
    assert ran.returncode == 0, said
    # Model: through the gateway, on the agent's token.
    assert fake.model_requests(), said
    assert all(r["headers"]["authorization"].startswith("Bearer tok-minted-") for r in fake.model_requests())
    # Tools and approvals: one approval, and the held call ran once, after a person decided it.
    assert len(fake.approvals) == 1, said
    assert fake.tool_calls == [(STEP_UP, {"repoName": "pallets/flask"})], said
    # Steps: they reached AuthFI, and carry no words of the run.
    spans = fake.exported_spans()
    assert spans, said
    assert "Failed to export" not in ran.stderr, said
    assert not any("All done." in str(span["attributes"]) for span in spans)
    print(job, sorted({span["name"] for span in spans}))
