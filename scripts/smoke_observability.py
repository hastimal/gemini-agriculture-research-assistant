#!/usr/bin/env python3
"""End-to-end observability stack smoke test with bounded retries.

Uses only the Python standard library so it can run on any host with Python 3
installed (macOS, Linux, CI runners) without requiring virtual environment setup.
"""

from __future__ import annotations

import argparse
import base64
import json
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

EXPECTED_DASHBOARD_UID = "agriculture-research-overview"
EXPECTED_DASHBOARD_TITLE = "Agriculture Research Assistant — Overview"
EXPECTED_TRACES_DASHBOARD_UID = "agriculture-research-traces"
EXPECTED_TRACES_DASHBOARD_TITLE = "Agriculture Research Assistant — Trace Explorer"
EXPECTED_SERVICE_NAME = "gemini-agriculture-research-assistant"

REQUIRED_PROMETHEUS_METRICS: tuple[str, ...] = (
    "agriculture_research_workflow_runs_total",
    "agriculture_research_workflow_success_total",
    "agriculture_research_workflow_duration_seconds_count",
    "agriculture_research_stage_duration_seconds_count",
    "agriculture_research_questions_generated",
    "agriculture_research_queries_generated",
    "agriculture_research_sources_retrieved",
    "agriculture_research_sources_deduplicated",
    "agriculture_research_evidence_items",
    "agriculture_research_claims_total",
    "agriculture_research_claims_supported",
    "agriculture_research_claims_partially_supported",
    "agriculture_research_claims_conflicting",
    "agriculture_research_claims_unknown",
    "agriculture_research_unsupported_claims_suppressed",
)


def _http_get(
    url: str,
    *,
    timeout: float = 5.0,
    basic_auth: tuple[str, str] | None = None,
) -> tuple[int, str]:
    req = urllib.request.Request(url, method="GET")
    if basic_auth is not None:
        token = base64.b64encode(f"{basic_auth[0]}:{basic_auth[1]}".encode()).decode("ascii")
        req.add_header("Authorization", f"Basic {token}")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = resp.read().decode("utf-8", errors="replace")
        return resp.status, body


def _poll_until(
    description: str,
    check_fn: Any,
    *,
    timeout_seconds: float = 45.0,
    interval_seconds: float = 2.0,
) -> Any:
    deadline = time.monotonic() + timeout_seconds
    last_err: str = "condition did not succeed"
    while time.monotonic() < deadline:
        try:
            result = check_fn()
            if result:
                print(f"  [PASS] {description}")
                return result
        except Exception as exc:
            last_err = str(exc)
        time.sleep(interval_seconds)
    raise RuntimeError(f"[FAIL] {description} timed out after {timeout_seconds:.0f}s: {last_err}")


def _check_tcp_port(host: str, port: int, timeout: float = 3.0) -> bool:
    with socket.create_connection((host, port), timeout=timeout):
        return True


def _run_demo_workflow_in_container(repo_root: Path, project_name: str) -> dict[str, Any]:
    compose_file = repo_root / "compose.yaml"
    cmd = [
        "docker",
        "compose",
        "-p",
        project_name,
        "-f",
        str(compose_file),
        "exec",
        "-T",
        "agriculture-research-app",
        "python",
        "scripts/demo_research.py",
        "--mode",
        "demo",
        "--json",
    ]
    proc = subprocess.run(
        cmd,
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Container demo workflow exited with {proc.returncode}: {proc.stderr.strip()}"
        )
    parsed: dict[str, Any] = json.loads(proc.stdout)
    return parsed


def run_smoke_suite(repo_root: Path, project_name: str) -> None:
    """Validate every service, provisioning target, trace export, and metric series."""
    print("Running end-to-end observability smoke validation...")

    # 1. Streamlit health check
    _poll_until(
        "Streamlit app health (http://localhost:8501/_stcore/health)",
        lambda: _http_get("http://localhost:8501/_stcore/health")[1].strip() == "ok",
        timeout_seconds=30.0,
    )

    # 1b. Google ADK Dev UI health & agent discovery
    _poll_until(
        "Google ADK Dev UI health & crop_research_agent discovery (http://localhost:8000/list-apps)",
        lambda: (
            "crop_research_agent" in json.loads(_http_get("http://localhost:8000/list-apps")[1])
        ),
        timeout_seconds=45.0,
    )

    # 1c. Create ADK session, verify state, and verify persistence across adk-dev-ui restart
    def _create_and_verify_adk_session() -> str:
        req = urllib.request.Request(
            "http://localhost:8000/apps/crop_research_agent/users/smoke_user/sessions",
            data=json.dumps({"state": {"selected_run_id": "demo_smoke_seed"}}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            if resp.status != 200:
                raise RuntimeError(f"ADK session creation returned HTTP {resp.status}")
            created = json.loads(resp.read().decode("utf-8"))
        sid = str(created.get("id") or "")
        if not sid:
            raise RuntimeError("ADK session creation did not return session id")
        if created.get("state", {}).get("selected_run_id") != "demo_smoke_seed":
            raise RuntimeError("ADK session state missing selected_run_id")
        return sid

    adk_session_id = _create_and_verify_adk_session()
    print(f"  [PASS] Created ADK Dev UI session (id={adk_session_id}) with selected_run_id")

    subprocess.run(
        [
            "docker",
            "compose",
            "-p",
            project_name,
            "-f",
            str(repo_root / "compose.yaml"),
            "restart",
            "adk-dev-ui",
        ],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
    )

    def _check_adk_session_persisted() -> bool:
        status, raw = _http_get(
            f"http://localhost:8000/apps/crop_research_agent/users/smoke_user/sessions/{adk_session_id}"
        )
        if status != 200:
            raise RuntimeError(f"Persisted ADK session returned HTTP {status}")
        data = json.loads(raw)
        return data.get("id") == adk_session_id

    _poll_until(
        f"ADK Dev UI session ({adk_session_id}) persisted across container restart",
        _check_adk_session_persisted,
        timeout_seconds=45.0,
    )

    # 2. OpenTelemetry Collector health + OTLP ports
    _poll_until(
        "OpenTelemetry Collector health (http://localhost:13133/)",
        lambda: _http_get("http://localhost:13133/")[0] == 200,
        timeout_seconds=30.0,
    )
    _poll_until(
        "OTLP gRPC endpoint reachable (localhost:4317)",
        lambda: _check_tcp_port("127.0.0.1", 4317),
        timeout_seconds=15.0,
    )
    _poll_until(
        "OTLP HTTP endpoint reachable (localhost:4318)",
        lambda: _check_tcp_port("127.0.0.1", 4318),
        timeout_seconds=15.0,
    )

    # 3. Tempo readiness
    _poll_until(
        "Tempo readiness (http://localhost:3200/ready)",
        lambda: "ready" in _http_get("http://localhost:3200/ready")[1].lower(),
        timeout_seconds=45.0,
    )

    # 4. Prometheus readiness + active scrape targets
    _poll_until(
        "Prometheus readiness (http://localhost:9090/-/ready)",
        lambda: _http_get("http://localhost:9090/-/ready")[0] == 200,
        timeout_seconds=30.0,
    )

    def _check_prom_targets() -> bool:
        _, raw = _http_get("http://localhost:9090/api/v1/targets")
        payload = json.loads(raw)
        active = payload.get("data", {}).get("activeTargets", [])
        collector_up = any(
            t.get("labels", {}).get("job") == "agriculture-research-otel-collector"
            and t.get("health") == "up"
            for t in active
        )
        if not collector_up:
            raise RuntimeError("Collector scrape target is not yet 'up' in Prometheus")
        return True

    _poll_until(
        "Prometheus active scrape target 'agriculture-research-otel-collector' is UP",
        _check_prom_targets,
        timeout_seconds=45.0,
    )

    # 5. Grafana health, provisioned datasources, and provisioned dashboard
    _poll_until(
        "Grafana health (http://localhost:3000/api/health)",
        lambda: (
            json.loads(_http_get("http://localhost:3000/api/health")[1]).get("database") == "ok"
        ),
        timeout_seconds=45.0,
    )

    def _check_grafana_datasources() -> bool:
        _, raw = _http_get(
            "http://localhost:3000/api/datasources",
            basic_auth=("admin", "admin"),
        )
        ds_list = json.loads(raw)
        uids = {item.get("uid") for item in ds_list if isinstance(item, dict)}
        if not {"prometheus", "tempo"}.issubset(uids):
            raise RuntimeError(f"Expected datasources prometheus & tempo, got {sorted(uids)}")
        return True

    _poll_until(
        "Grafana provisioned Prometheus and Tempo datasources",
        _check_grafana_datasources,
        timeout_seconds=30.0,
    )

    def _check_grafana_dashboard() -> bool:
        _, raw = _http_get(
            f"http://localhost:3000/api/dashboards/uid/{EXPECTED_DASHBOARD_UID}",
            basic_auth=("admin", "admin"),
        )
        dash = json.loads(raw).get("dashboard", {})
        if dash.get("uid") != EXPECTED_DASHBOARD_UID:
            raise RuntimeError(f"Unexpected dashboard uid: {dash.get('uid')}")
        if dash.get("title") != EXPECTED_DASHBOARD_TITLE:
            raise RuntimeError(f"Unexpected dashboard title: {dash.get('title')}")
        return True

    _poll_until(
        f"Grafana provisioned dashboard '{EXPECTED_DASHBOARD_TITLE}' ({EXPECTED_DASHBOARD_UID})",
        _check_grafana_dashboard,
        timeout_seconds=30.0,
    )

    def _check_grafana_traces_dashboard() -> bool:
        _, raw = _http_get(
            f"http://localhost:3000/api/dashboards/uid/{EXPECTED_TRACES_DASHBOARD_UID}",
            basic_auth=("admin", "admin"),
        )
        dash = json.loads(raw).get("dashboard", {})
        if dash.get("uid") != EXPECTED_TRACES_DASHBOARD_UID:
            raise RuntimeError(f"Unexpected traces dashboard uid: {dash.get('uid')}")
        if dash.get("title") != EXPECTED_TRACES_DASHBOARD_TITLE:
            raise RuntimeError(f"Unexpected traces dashboard title: {dash.get('title')}")
        return True

    _poll_until(
        f"Grafana provisioned dashboard '{EXPECTED_TRACES_DASHBOARD_TITLE}' "
        f"({EXPECTED_TRACES_DASHBOARD_UID})",
        _check_grafana_traces_dashboard,
        timeout_seconds=30.0,
    )

    # 6. Trigger deterministic demo research workflow inside app container
    demo_payload = _run_demo_workflow_in_container(repo_root, project_name)
    trace_info = demo_payload.get("trace", {})
    trace_id = trace_info.get("trace_id")
    if not trace_id:
        raise RuntimeError("Demo workflow response did not include an OpenTelemetry trace_id.")
    print(f"  [PASS] Executed deterministic demo workflow (trace_id={trace_id})")

    # 7. Verify nested trace spans appear in Tempo without sensitive content
    def _check_tempo_trace() -> bool:
        status, raw = _http_get(f"http://localhost:3200/api/traces/{trace_id}")
        if status != 200:
            raise RuntimeError(f"Tempo returned HTTP {status}")
        if "agriculture_research.workflow" not in raw:
            raise RuntimeError("Trace payload missing 'agriculture_research.workflow' span")
        if "agriculture_research.verification" not in raw:
            raise RuntimeError("Trace payload missing nested stage spans")
        lowered = raw.lower()
        for forbidden in ("gemini_api_key", "raw_prompt", "https://fao.org"):
            if forbidden in lowered:
                raise RuntimeError(f"Sensitive content '{forbidden}' leaked into Tempo trace!")
        return True

    _poll_until(
        f"Tempo ingested nested workflow trace ({trace_id}) with clean redaction",
        _check_tempo_trace,
        timeout_seconds=45.0,
    )

    def _check_tempo_search() -> bool:
        q = urllib.parse.quote(f'{{resource.service.name="{EXPECTED_SERVICE_NAME}"}}')
        _, raw = _http_get(f"http://localhost:3200/api/search?q={q}&limit=10")
        traces = json.loads(raw).get("traces", [])
        if not traces:
            raise RuntimeError("Tempo TraceQL search returned 0 traces for service")
        return True

    _poll_until(
        f"Tempo TraceQL search finds traces for '{EXPECTED_SERVICE_NAME}'",
        _check_tempo_search,
        timeout_seconds=45.0,
    )

    # 8. Verify agriculture research metrics are queryable in Prometheus
    def _check_prometheus_metrics() -> bool:
        missing_metrics: list[str] = []
        for metric_name in REQUIRED_PROMETHEUS_METRICS:
            q = urllib.parse.quote(metric_name)
            _, raw = _http_get(f"http://localhost:9090/api/v1/query?query={q}")
            data = json.loads(raw).get("data", {}).get("result", [])
            if not data:
                missing_metrics.append(metric_name)
                continue
            total_val = sum(float(series["value"][1]) for series in data)
            if total_val <= 0:
                missing_metrics.append(f"{metric_name}<=0")
        if missing_metrics:
            raise RuntimeError(f"Metrics not yet populated in Prometheus: {missing_metrics[:4]}")
        return True

    _poll_until(
        f"Prometheus serves all {len(REQUIRED_PROMETHEUS_METRICS)} populated workflow metrics",
        _check_prometheus_metrics,
        timeout_seconds=45.0,
    )

    # 9. Verify anonymous Grafana /explore access & Tempo proxy without login cookies/credentials
    class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
        def redirect_request(
            self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str
        ) -> Any:
            return None

    def _check_anonymous_explore_and_tempo_proxy() -> bool:
        opener = urllib.request.build_opener(_NoRedirectHandler())
        try:
            with opener.open("http://localhost:3000/explore", timeout=5.0) as resp:
                if resp.status != 200:
                    raise RuntimeError(f"Expected HTTP 200 on /explore, got {resp.status}")
        except urllib.error.HTTPError as http_err:
            loc = http_err.headers.get("Location", "")
            raise RuntimeError(
                f"Anonymous /explore redirected ({http_err.code}) to '{loc}' instead of serving 200"
            ) from http_err

        # Verify Tempo datasource accessible anonymously via Grafana API
        _, ds_raw = _http_get("http://localhost:3000/api/datasources/uid/tempo")
        ds_obj = json.loads(ds_raw)
        if ds_obj.get("uid") != "tempo":
            raise RuntimeError("Anonymous Grafana Tempo datasource lookup failed")

        # Execute TraceQL query anonymously via Grafana Tempo proxy
        q_anon = urllib.parse.quote(f'{{resource.service.name="{EXPECTED_SERVICE_NAME}"}}')
        _, search_raw = _http_get(
            f"http://localhost:3000/api/datasources/proxy/uid/tempo/api/search?q={q_anon}&limit=5"
        )
        traces = json.loads(search_raw).get("traces", [])
        if not traces:
            raise RuntimeError("Anonymous Grafana Tempo proxy TraceQL search returned 0 traces")

        # Open returned trace via Grafana Tempo proxy without authentication
        first_tid = traces[0]["traceID"]
        trace_status, trace_raw = _http_get(
            f"http://localhost:3000/api/datasources/proxy/uid/tempo/api/traces/{first_tid}"
        )
        if trace_status != 200 or "batches" not in trace_raw:
            raise RuntimeError(f"Anonymous Tempo trace fetch failed for {first_tid}")

        # Verify dashboard Explore links point to /explore (never /)
        for uid in (EXPECTED_DASHBOARD_UID, EXPECTED_TRACES_DASHBOARD_UID):
            _, dash_raw = _http_get(f"http://localhost:3000/api/dashboards/uid/{uid}")
            dash = json.loads(dash_raw).get("dashboard", {})
            explore_links = [
                lnk.get("url", "")
                for lnk in dash.get("links", [])
                if "tempo" in lnk.get("title", "").lower()
            ]
            if not explore_links or not all(u.startswith("/explore") for u in explore_links):
                raise RuntimeError(f"Dashboard {uid} has invalid Explore link(s): {explore_links}")
        return True

    _poll_until(
        "Anonymous Grafana /explore, Tempo TraceQL proxy, exact trace fetch, and dashboard links",
        _check_anonymous_explore_and_tempo_proxy,
        timeout_seconds=30.0,
    )

    print("All observability smoke checks passed!")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate the running Docker Compose observability stack."
    )
    parser.add_argument(
        "--project-name",
        default="gemini-agriculture-research",
        help="Docker Compose project name (default: gemini-agriculture-research).",
    )
    args = parser.parse_args(argv)
    repo_root = Path(__file__).resolve().parents[1]

    try:
        run_smoke_suite(repo_root=repo_root, project_name=args.project_name)
    except Exception as exc:
        print(str(exc), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
