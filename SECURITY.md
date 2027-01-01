# Security Policy

## Scope

Dyalith interacts directly with Linux kernel device nodes (`/dev/nvidiactl`,
`/dev/nvidia*`, `/dev/nvidia-uvm`), maps GPU memory via `ioctl`/`mmap`, emits raw
`sm_70` machine code, and exposes an OpenAI-compatible HTTP/SSE API server with
integrated `dyalith-shield` prompt-injection and tool-egress defenses.

## Supported Versions

Security fixes are applied to the `main` branch (`0.2.x`).

## Reporting a Vulnerability

Please **do not** open a public GitHub issue for security vulnerabilities (including
kernel `ioctl`/memory-safety issues, HTTP parser or auth bypasses, or `dyalith-shield`
policy bypasses).

Instead, report vulnerabilities privately through **GitHub Security Advisories**
("Report a vulnerability" in the repository's **Security** tab at
`https://github.com/dyalith/dyalith/security/advisories/new`).

Please include:
- A clear description of the vulnerability and affected crate/module.
- Minimal reproduction steps or proof-of-concept input.
- Hardware/driver environment (kernel version, NVIDIA driver version, GPU model) if
  relevant to `dyalith-hal-nvrm` or `dyalith-isa-sm70`.

## Hardening Notes for Operators

- Bind `--host 127.0.0.1` (default) unless fronted by TLS and a strong `--api-key`.
- Keep `shield_tier2_endpoint` bound strictly to local loopback (`127.0.0.1`,
  `localhost`, or `[::1]`) — enforced by `validate_loopback_tier2_endpoint`.
- Never commit `config.json` files containing live `api_key` values.
