#!/usr/bin/env bash
# Orchestrate the complete local Docker Compose observability stack for
# Gemini Agriculture Research Assistant (macOS & Linux compatible).

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
COMPOSE_FILE="${REPO_ROOT}/compose.yaml"
PROJECT_NAME="${COMPOSE_PROJECT_NAME:-gemini-agriculture-research}"
WAIT_TIMEOUT_SECONDS="${AGRI_STARTUP_TIMEOUT_SECONDS:-150}"

SERVICES=(
  "tempo"
  "otel-collector"
  "prometheus"
  "grafana"
  "agriculture-research-app"
  "adk-dev-ui"
)

REQUIRED_FILES=(
  "${COMPOSE_FILE}"
  "${REPO_ROOT}/Dockerfile"
  "${REPO_ROOT}/scripts/smoke_observability.py"
  "${REPO_ROOT}/observability/otel-collector/config.yaml"
  "${REPO_ROOT}/observability/tempo/tempo.yaml"
  "${REPO_ROOT}/observability/prometheus/prometheus.yml"
  "${REPO_ROOT}/observability/grafana/provisioning/datasources/datasources.yaml"
  "${REPO_ROOT}/observability/grafana/provisioning/dashboards/dashboards.yaml"
  "${REPO_ROOT}/observability/grafana/dashboards/agriculture-research-overview.json"
)

on_interrupt() {
  echo "" >&2
  echo "Interrupted (Ctrl+C). Containers left in current state; run './scripts/run_all.sh stop' to stop them." >&2
  exit 130
}
trap on_interrupt INT TERM

usage() {
  cat <<'EOF'
Usage:
  ./scripts/run_all.sh [demo|live|stop|restart [demo|live]|status|logs [service]|smoke|clean]

Commands:
  demo              Start the full stack in deterministic offline Demo Mode (default; no API key required)
  live              Start the full stack in Live Gemini + Google Search Grounding mode (requires GEMINI_API_KEY)
  stop              Stop running containers while preserving observability volumes
  restart [mode]    Restart the stack in 'demo' (default) or 'live' mode
  status            Show container health status and service URLs
  logs [service]    Follow logs for all services or a single service
  smoke             Run end-to-end health, trace, metric, and Grafana provisioning smoke checks
  clean             Stop containers and remove local project observability volumes (tempo, prometheus, grafana)
EOF
}

compose_cmd() {
  docker compose --project-directory "${REPO_ROOT}" --env-file /dev/null \
    -p "${PROJECT_NAME}" -f "${COMPOSE_FILE}" "$@"
}

check_prerequisites() {
  if ! command -v docker >/dev/null 2>&1; then
    echo "Error: 'docker' CLI is not installed or not on PATH." >&2
    exit 1
  fi
  if ! docker info >/dev/null 2>&1; then
    echo "Error: Docker daemon is not running or not reachable. Start Docker Desktop / dockerd first." >&2
    exit 1
  fi
  if ! docker compose version >/dev/null 2>&1; then
    echo "Error: 'docker compose' plugin (v2) is not available." >&2
    exit 1
  fi
  if ! command -v python3 >/dev/null 2>&1; then
    echo "Error: 'python3' is required on the host to execute smoke checks." >&2
    exit 1
  fi

  local f
  for f in "${REQUIRED_FILES[@]}"; do
    if [[ ! -f "${f}" ]]; then
      echo "Error: Required repository file not found: ${f}" >&2
      exit 1
    fi
  done
}

is_placeholder_key() {
  local raw="$1"
  local lower
  lower="$(printf '%s' "${raw}" | tr '[:upper:]' '[:lower:]')"
  case "${lower}" in
    ""|"xxx"|"your_api_key_here"|"your_gemini_api_key_here"|"changeme"|"replace_me")
      return 0
      ;;
    *)
      return 1
      ;;
  esac
}

read_dotenv_value() {
  local target_key="$1"
  local dotenv_path="${REPO_ROOT}/.env"
  if [[ ! -f "${dotenv_path}" ]]; then
    return 0
  fi
  local line key val
  while IFS= read -r line || [[ -n "${line}" ]]; do
    # Strip leading whitespace and ignore comments/blank lines
    line="${line#"${line%%[![:space:]]*}"}"
    if [[ -z "${line}" || "${line}" == \#* ]]; then
      continue
    fi
    if [[ "${line}" == export[[:space:]]* ]]; then
      line="${line#export }"
      line="${line#"${line%%[![:space:]]*}"}"
    fi
    if [[ "${line}" == *"="* ]]; then
      key="${line%%=*}"
      val="${line#*=}"
      key="${key%"${key##*[![:space:]]}"}"
      if [[ "${key}" == "${target_key}" ]]; then
        val="${val#"${val%%[![:space:]]*}"}"
        val="${val%"${val##*[![:space:]]}"}"
        if [[ "${val}" == \"*\" && "${val}" == *\" ]]; then
          val="${val:1:${#val}-2}"
        elif [[ "${val}" == \'*\' && "${val}" == *\' ]]; then
          val="${val:1:${#val}-2}"
        fi
        printf '%s' "${val}"
        return 0
      fi
    fi
  done < "${dotenv_path}"
}

resolve_live_credentials() {
  local resolved="${GEMINI_API_KEY:-}"
  if is_placeholder_key "${resolved}"; then
    resolved="${GOOGLE_API_KEY:-}"
  fi
  if is_placeholder_key "${resolved}"; then
    resolved="$(read_dotenv_value "GEMINI_API_KEY")"
  fi
  if is_placeholder_key "${resolved}"; then
    resolved="$(read_dotenv_value "GOOGLE_API_KEY")"
  fi

  if is_placeholder_key "${resolved}"; then
    echo "Error: Live mode requires a valid GEMINI_API_KEY in your shell environment or untracked .env file." >&2
    echo "Set GEMINI_API_KEY or run './scripts/run_all.sh demo' for zero-credential Demo Mode." >&2
    exit 2
  fi

  export GEMINI_API_KEY="${resolved}"
}

print_endpoints() {
  cat <<'EOF'

Crop Research Assistant: http://localhost:8501
Google ADK Dev UI:       http://localhost:8000
Grafana:                 http://localhost:3000
Prometheus:              http://localhost:9090
Tempo:                   http://localhost:3200
OTLP gRPC:               localhost:4317
OTLP HTTP:               localhost:4318

ADK Agent: crop_research_agent
ADK Sessions: persistent local SQLite
ADK State: visible in the State inspector
ADK Events: visible in the Events panel
ADK Evaluations: available in the Eval tab
EOF
}

service_health_state() {
  local svc="$1"
  local cid
  cid="$(compose_cmd ps -q "${svc}" 2>/dev/null || true)"
  if [[ -z "${cid}" ]]; then
    printf 'missing'
    return 0
  fi
  docker inspect --format '{{if .State.Health}}{{.State.Health.Status}}{{else}}{{.State.Status}}{{end}}' "${cid}" 2>/dev/null || printf 'unknown'
}

wait_for_all_healthy() {
  echo "Waiting up to ${WAIT_TIMEOUT_SECONDS}s for all services to report healthy..."
  local elapsed=0
  local step=2
  local svc state all_ok

  while (( elapsed < WAIT_TIMEOUT_SECONDS )); do
    all_ok=1
    for svc in "${SERVICES[@]}"; do
      state="$(service_health_state "${svc}")"
      if [[ "${state}" == "unhealthy" || "${state}" == "exited" || "${state}" == "dead" ]]; then
        echo "Error: Service '${svc}' entered failure state '${state}'." >&2
        echo "--- Recent logs for ${svc} ---" >&2
        compose_cmd logs --tail=60 "${svc}" >&2 || true
        return 1
      fi
      if [[ "${state}" != "healthy" ]]; then
        all_ok=0
      fi
    done

    if (( all_ok == 1 )); then
      echo "All ${#SERVICES[@]} containers reported healthy."
      return 0
    fi

    sleep "${step}"
    elapsed=$(( elapsed + step ))
  done

  echo "Error: Timed out after ${WAIT_TIMEOUT_SECONDS}s waiting for services to become healthy:" >&2
  for svc in "${SERVICES[@]}"; do
    state="$(service_health_state "${svc}")"
    echo "  - ${svc}: ${state}" >&2
    if [[ "${state}" != "healthy" ]]; then
      echo "--- Recent logs for ${svc} ---" >&2
      compose_cmd logs --tail=50 "${svc}" >&2 || true
    fi
  done
  return 1
}

start_stack() {
  local mode="$1"
  check_prerequisites

  if [[ "${mode}" == "live" ]]; then
    resolve_live_credentials
    export AGRI_RESEARCH_MODE="live"
    echo "Starting Gemini Agriculture Research Assistant + Observability Stack in LIVE mode..."
  else
    export AGRI_RESEARCH_MODE="demo"
    export GEMINI_API_KEY=""
    echo "Starting Gemini Agriculture Research Assistant + Observability Stack in DEMO mode..."
  fi

  # Pass --env-file /dev/null so Compose never auto-reads .env secrets during demo mode;
  # explicit exported environment variables above control runtime behavior cleanly.
  docker compose --project-directory "${REPO_ROOT}" --env-file /dev/null \
    -p "${PROJECT_NAME}" -f "${COMPOSE_FILE}" up -d --build --remove-orphans

  wait_for_all_healthy
  python3 "${REPO_ROOT}/scripts/smoke_observability.py" --project-name "${PROJECT_NAME}"

  echo ""
  compose_cmd ps
  print_endpoints
}

stop_stack() {
  check_prerequisites
  echo "Stopping '${PROJECT_NAME}' containers (observability volumes preserved)..."
  docker compose --project-directory "${REPO_ROOT}" --env-file /dev/null \
    -p "${PROJECT_NAME}" -f "${COMPOSE_FILE}" down --remove-orphans
}

clean_stack() {
  check_prerequisites
  echo "WARNING: Removing '${PROJECT_NAME}' containers AND permanently deleting local observability & ADK volumes (tempo_data, prometheus_data, grafana_data, shared_runs_data, adk_data — including persistent ADK sessions and artifacts)..."
  docker compose --project-directory "${REPO_ROOT}" --env-file /dev/null \
    -p "${PROJECT_NAME}" -f "${COMPOSE_FILE}" down -v --remove-orphans
  echo "Local observability and ADK volumes removed."
}

main() {
  local action="${1:-demo}"

  case "${action}" in
    demo)
      start_stack "demo"
      ;;
    live)
      start_stack "live"
      ;;
    stop)
      stop_stack
      ;;
    restart)
      local restart_mode="${2:-demo}"
      if [[ "${restart_mode}" != "demo" && "${restart_mode}" != "live" ]]; then
        echo "Error: Invalid restart mode '${restart_mode}'. Expected 'demo' or 'live'." >&2
        usage >&2
        exit 1
      fi
      stop_stack
      start_stack "${restart_mode}"
      ;;
    status)
      check_prerequisites
      compose_cmd ps
      print_endpoints
      ;;
    logs)
      check_prerequisites
      shift || true
      compose_cmd logs -f "$@"
      ;;
    smoke)
      check_prerequisites
      python3 "${REPO_ROOT}/scripts/smoke_observability.py" --project-name "${PROJECT_NAME}"
      ;;
    clean)
      clean_stack
      ;;
    -h|--help|help)
      usage
      ;;
    *)
      echo "Error: Unknown command or mode '${action}'." >&2
      usage >&2
      exit 1
      ;;
  esac
}

main "$@"
