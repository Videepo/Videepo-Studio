# Contributing to Videepo Studio

Thank you for your interest in contributing to **Videepo Studio**!

## Development Setup

1. **Backend (Python 3.12+ & FFmpeg on `PATH`):**
   ```powershell
   cd backend
   python -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   .\.venv\Scripts\python.exe -m pytest -q
   ```
2. **Frontend (Node.js 22+):**
   ```powershell
   cd frontend
   npm ci
   npm test
   npm run build
   ```

## Pull Request Guidelines

- Keep PRs focused on a single cohesive improvement or bug fix.
- Include unit or regression tests (`backend/tests/` or `frontend/src/**/*.test.tsx`) for behavioral changes.
- Do **not** include copyrighted third-party television/film frames, proprietary model weights, hardcoded local absolute paths, or credentials in commits or test fixtures.

## Contributor License Agreement (Inbound Grant)

Because Videepo Studio is dual-licensed under **GNU AGPLv3** and the **Videepo Commercial Enterprise License** (see [COMMERCIAL_LICENSE.md](./COMMERCIAL_LICENSE.md)), submitting a Pull Request or patch constitutes your agreement to the following terms:

1. You represent that the contribution is your original work and that you have the legal right to grant this license.
2. You retain copyright to your contribution while granting the Videepo Studio project maintainers (`Videepo`) a perpetual, worldwide, non-exclusive, royalty-free, irrevocable license to use, modify, sublicense, and distribute your contribution under **both** the GNU Affero General Public License v3.0 (`AGPL-3.0`) and commercial license terms.
