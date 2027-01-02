# Videepo Kubernetes + PostgreSQL + Remote GPU Worker Deployment Runbook

> **Security Rule:** Never commit raw secrets, tokens, or API keys to Git. Create `videepo-secrets` out-of-band via protected stdin in your Kubernetes cluster after the `videepo` namespace baseline converges.

## 1. Out-of-Band Secret Delivery

```bash
kubectl -n videepo apply -f - <<'EOF'
apiVersion: v1
kind: Secret
metadata:
  name: videepo-secrets
type: Opaque
stringData:
  POSTGRES_PASSWORD: "<GENERATED_32B_HEX>"
  VIDEEPO_ADMIN_PASSWORD: "<STRONG_ADMIN_PASSWORD>"
  VIDEEPO_DATABASE_URL: "postgresql://videepo:<GENERATED_32B_HEX>@videepo-postgres.videepo.svc.cluster.local:5432/videepo"
  VIDEEPO_GPU_AGENT_TOKEN: "<GENERATED_32B_HEX>"
  # Optional Frontier keys:
  OPENAI_API_KEY: ""
  GEMINI_API_KEY: ""
EOF
```

## 2. Dedicated GPU Host Firewall Scoping

Scope inbound access on `:8189` (ComfyUI), `:11434` (vLLM Vision), and `:8190` (`videepo-gpu-agent`) strictly to your Kubernetes worker node IPs (for example `192.0.2.21`, `192.0.2.22`):

```powershell
New-NetFirewallRule -DisplayName "Videepo K8s Workers -> GPU Host" `
  -Direction Inbound -Action Allow -Protocol TCP `
  -LocalPort 8189,11434,8190 `
  -RemoteAddress 192.0.2.21,192.0.2.22 `
  -Profile Private
```

Start the Windows GPU Agent with matching `VIDEEPO_GPU_AGENT_TOKEN`:

```powershell
$env:VIDEEPO_GPU_AGENT_TOKEN = "<SAME_TOKEN_AS_K8S_SECRET>"
.\start-gpu-agent.ps1 -BindHost 0.0.0.0 -Port 8190
```

## 3. SQLite -> PostgreSQL Migration & SHA-256 Verification

Dry-run read-only against a local Windows SQLite database anytime:

```powershell
.\backend\.venv\Scripts\python.exe .\scripts\migrate_sqlite_to_postgres.py `
  --sqlite-path .\data\videepo.db `
  --path-map-json '{"C:/Videepo/data":"/data/videepo"}' `
  --dry-run
```

To execute cutover via temporary loopback `kubectl port-forward svc/videepo-postgres 15432:5432 -n videepo`:

```powershell
.\backend\.venv\Scripts\python.exe .\scripts\migrate_sqlite_to_postgres.py `
  --sqlite-path .\data\videepo.db `
  --postgres-url "postgresql://videepo:<PASS>@127.0.0.1:15432/videepo" `
  --path-map-json '{"C:/Videepo/data":"/data/videepo"}'
```
