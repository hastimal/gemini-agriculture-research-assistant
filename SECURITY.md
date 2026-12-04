# Security Policy

## Supported Versions

| Version | Supported |
| :--- | :--- |
| `0.1.x` | Yes |

## Security Controls Built Into This Repository

- **Environment-Only Secrets:** API keys (`GEMINI_API_KEY`) are loaded strictly from environment variables via `SecretStr` in `agriculture_research.config.Settings`. No credentials, service-account JSON files, or `.env` files are tracked in Git or copied into Docker images.
- **Automatic Log & Telemetry Redaction:** `RedactingJsonFormatter` and `InMemoryTelemetryStore` automatically redact `AIza...` keys, OAuth tokens, `Bearer` headers, URL query parameters, and prompt/credential attributes before logging or storing OpenTelemetry spans.
- **Non-Root Container Runtime:** The production `Dockerfile` runs as an unprivileged user (`appuser`, UID `1000`).
- **Least-Privilege CI:** GitHub Actions workflows run with `permissions: contents: read`.

## Reporting a Vulnerability

Please **do not** open a public GitHub issue for suspected security vulnerabilities or accidental credential exposure.

1. Use [GitHub Private Vulnerability Reporting](https://github.com/hastimal/gemini-agriculture-research-assistant/security/advisories/new) on this repository.
2. Include steps to reproduce, affected files/versions, and potential impact.
3. You can expect an initial acknowledgment within 72 hours.
