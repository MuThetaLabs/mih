# Security Policy (`MuThetaLabs/mih`)

## Supported Versions

| Version | Supported |
| --- | :---: |
| `0.2.x` | Yes |
| `< 0.2.0` | No |

## Reporting a Vulnerability

Please **do not** report security vulnerabilities through public GitHub issues or pull requests.

Use one of the following private channels:
1. **GitHub Security Advisories (preferred):** Open a private report on `MuThetaLabs/mih` via **Security -> Advisories -> Report a vulnerability**.
2. **Direct maintainer contact:** Email `mtenorio@mutheta.dev` with subject `[SECURITY] MuThetaLabs/mih: <short summary>`.

Include the affected component (pack parser, codec kernel, or verifier), minimal reproduction steps, and version details. We acknowledge reports within 72 hours and triage within 7 calendar days.

## Security Design Notes

- Treat third-party `.mih` pack headers and metadata as untrusted input; validate bounds before allocation or decoding.
- `Mih` includes zero telemetry, analytics, or auto-updater network calls.
