# Security Policy

## Supported Versions

Security fixes are applied to the latest `main` release branch of Videepo Studio.

| Version | Supported |
| :--- | :--- |
| `0.9.x` (`main`) | Yes |
| `< 0.9.0` | No |

## Reporting a Vulnerability

**Please do not open public GitHub issues for suspected security vulnerabilities.**

Instead, report vulnerabilities privately through either:
1. **GitHub Private Vulnerability Reporting:** Click **Security → Report a vulnerability** on the [Videepo GitHub repository](https://github.com/Videepo/Videepo-Studio/security/advisories/new).
2. **Email:** Send details and reproduction steps to `security@videepo.com`.

We aim to acknowledge reports within **48 hours** and coordinate a fix and advisory credit prior to public disclosure.

---

## Safe Deployment Defaults

Videepo Studio is designed **local-first** (`127.0.0.1`):

- **Local Workstation Mode (Default):** Both the FastAPI backend (`127.0.0.1:8788`) and Vite UI (`127.0.0.1:5178`) bind strictly to loopback, with Cross-Site Request Forgery (`Origin` / `Sec-Fetch-Site`) middleware blocking cross-origin browser mutations.
- **LAN / Container / Multi-User Mode:**
  - Never expose port `8788`, ComfyUI (`:8189`), vLLM (`:11434`), or `videepo-gpu-agent` (`:8190`) directly to the public internet without TLS and authentication.
  - Set `VIDEEPO_ADMIN_PASSWORD` (and/or `VIDEEPO_API_TOKEN` for headless automation) before binding `VIDEEPO_HOST=0.0.0.0`.
  - When running behind a reverse proxy (Caddy, Nginx, Traefik), restrict `VIDEEPO_FORWARDED_ALLOW_IPS` strictly to your trusted proxy IP rather than `*`.
  - Scope `videepo-gpu-agent` (`:8190`) with a high-entropy `VIDEEPO_GPU_AGENT_TOKEN` and host firewall allowlists.
- **API Key Vault:** Frontier provider keys are stored out-of-repo under `data/secrets/` using Windows DPAPI (`dpapi:`) on Windows or scrypt + SHAKE256 + HMAC-SHA256 authenticated encryption (`enc1:`, keyed by `VIDEEPO_VAULT_KEY`) on Linux/macOS. In production containers, injecting secrets via runtime environment variables (`GEMINI_API_KEY`, `OPENAI_API_KEY`, etc.) is recommended.
