---
title: Security & Split GPU Worker
description: Hardened authentication defaults, CSRF and vault protections, and Kubernetes + remote GPU worker deployment.
---

## Security Architecture

Videepo Studio ships secure-by-default for both single-user workstations and shared multi-user studio LANs:

- **Loopback Auto-Admin (`127.0.0.1` Only):** On a local workstation (`127.0.0.1:5178` / `127.0.0.1:8788`), direct loopback connections without `X-Forwarded-For` headers sign in automatically for zero-friction solo editing.
- **CSRF `Origin` & `Sec-Fetch-Site` Protection:** State-mutating HTTP methods (`POST`, `PUT`, `PATCH`, `DELETE`) reject cross-origin browser requests (`403`), protecting local users against drive-by browser CSRF attacks.
- **Fail-Closed Remote & Container Auth:** Any request arriving over a non-loopback interface or reverse proxy requires a valid `HttpOnly` `SameSite=Lax` session cookie (`scrypt` password hashing) or an `Authorization: Bearer <VIDEEPO_API_TOKEN>` header across all REST routers and `/api/v1/ws` WebSockets.
- **Role-Based Multi-User Access:** Supports `admin`, `creator`, and `viewer` accounts with per-user storage quotas, Frontier API budget caps, and explicit project sharing (`co_director` / `viewer`). Host-filesystem path attachment (`/source/attach`, `/projects/import`) and system settings mutations require `admin`.
- **Encrypted Secret Vault:** Optional cloud API keys stored through Studio Settings use native **Windows DPAPI** on Windows and authenticated **scrypt + SHAKE256 + HMAC-SHA256 (`enc1:`)** keyed by `VIDEEPO_VAULT_KEY` on Linux/macOS.

---

## Split Web Control Plane + Dedicated GPU Worker

For multi-user studio setups or zero-downtime rolling updates, Videepo can run its web/API control plane in Docker or Kubernetes backed by **PostgreSQL 16** while delegating GPU tasks to a dedicated workstation:

1. **Stateless Control Plane (`Dockerfile` & `deploy/k8s/`):** Runs non-root (`UID 65532`, `readOnlyRootFilesystem: true`, `PodSecurity: restricted`) with `<300 MiB` RAM footprint and zero-downtime ComfyUI prompt handoff/reattachment across pod rollouts.
2. **Scoped GPU Agent (`start-gpu-agent.ps1`):** Runs on the GPU workstation (`:8190`), authenticated via constant-time `X-Videepo-Agent-Token` (`VIDEEPO_GPU_AGENT_TOKEN`) and host firewall IP allowlists.

See [`deploy/k8s/README.md`](https://github.com/Videepo/Videepo-Studio/blob/main/deploy/k8s/README.md) in the repository for complete Kubernetes manifests and SQLite-to-PostgreSQL migration instructions.
