#!/usr/bin/env python3
"""
Deterministic SQLite -> PostgreSQL migrator & verifier for Videepo.

Features:
  - Opens source SQLite read-only (`mode=ro`) so it is 100% safe to dry-run against a live database.
  - Computes topological foreign-key table ordering automatically via `PRAGMA foreign_key_list`.
  - Optionally rewrites Windows storage prefixes -> Linux NFS mount prefixes (`--path-map-json`).
  - Initializes PostgreSQL schema via `app.db.init_db()`, upserts all rows idempotently (`ON CONFLICT`),
    and verifies exact per-table row counts + Primary-Key SHA-256 digests before reporting PASS.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sqlite3
import sys
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

PATH_COLUMN_SUFFIXES = ("_path", "work_dir", "dataset_dir", "destination_dir")


def parse_path_map(raw_json: str) -> List[Tuple[str, str]]:
    if not raw_json.strip():
        return []
    parsed = json.loads(raw_json)
    if not isinstance(parsed, dict):
        raise ValueError("--path-map-json must be a JSON object mapping source prefixes to target prefixes")
    pairs: List[Tuple[str, str]] = []
    for k, v in parsed.items():
        ks = str(k or "").replace("\\", "/").rstrip("/")
        vs = str(v or "").replace("\\", "/").rstrip("/")
        if ks and vs:
            pairs.append((ks, vs))
    pairs.sort(key=lambda item: len(item[0]), reverse=True)
    return pairs


def rewrite_path_string(val: str, pairs: Sequence[Tuple[str, str]]) -> Tuple[str, bool]:
    if not val or not pairs:
        return val, False
    norm = val.replace("\\", "/")
    norm_low = norm.lower()
    for src_prefix, dst_prefix in pairs:
        src_low = src_prefix.lower()
        if norm_low == src_low:
            return dst_prefix, dst_prefix != val
        if norm_low.startswith(src_low + "/"):
            rewritten = dst_prefix + norm[len(src_prefix):]
            return rewritten, rewritten != val
    return val, False


def rewrite_json_value(obj: Any, pairs: Sequence[Tuple[str, str]]) -> Tuple[Any, int]:
    if not pairs:
        return obj, 0
    if isinstance(obj, str):
        new_s, changed = rewrite_path_string(obj, pairs)
        return new_s, (1 if changed else 0)
    if isinstance(obj, list):
        total = 0
        out_list = []
        for item in obj:
            ri, c = rewrite_json_value(item, pairs)
            out_list.append(ri)
            total += c
        return out_list, total
    if isinstance(obj, dict):
        total = 0
        out_dict = {}
        for k, v in obj.items():
            rv, c = rewrite_json_value(v, pairs)
            out_dict[k] = rv
            total += c
        return out_dict, total
    return obj, 0


def rewrite_row_values(
    cols: Sequence[str],
    row_tuple: Sequence[Any],
    pairs: Sequence[Tuple[str, str]],
) -> Tuple[Tuple[Any, ...], int]:
    if not pairs:
        return tuple(row_tuple), 0
    out: List[Any] = []
    rewrites = 0
    for col, val in zip(cols, row_tuple):
        if isinstance(val, str) and val:
            if col.endswith(PATH_COLUMN_SUFFIXES):
                nv, chg = rewrite_path_string(val, pairs)
                if chg:
                    rewrites += 1
                out.append(nv)
                continue
            if col.endswith("_json") and (val.startswith("{") or val.startswith("[")):
                try:
                    parsed = json.loads(val)
                    rewritten_obj, cnt = rewrite_json_value(parsed, pairs)
                    if cnt > 0:
                        rewrites += cnt
                        out.append(json.dumps(rewritten_obj))
                        continue
                except Exception:
                    pass
        out.append(val)
    return tuple(out), rewrites


def open_sqlite_readonly(sqlite_path: Path) -> sqlite3.Connection:
    if not sqlite_path.is_file():
        raise FileNotFoundError(f"SQLite database not found: {sqlite_path}")
    uri = f"file:{sqlite_path.resolve().as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=30.0)
    conn.row_factory = sqlite3.Row
    return conn


def discover_sqlite_schema_order(sq_conn: sqlite3.Connection) -> Tuple[List[str], Dict[str, List[str]], Dict[str, List[str]]]:
    """
    Return `(ordered_tables, table_columns, table_pk_columns)` sorted in topological
    parent-before-child foreign-key order.
    """
    tables = sorted(
        r["name"]
        for r in sq_conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
        ).fetchall()
    )
    table_set = set(tables)
    cols_map: Dict[str, List[str]] = {}
    pks_map: Dict[str, List[str]] = {}
    deps: Dict[str, set[str]] = {t: set() for t in tables}
    dependents: Dict[str, set[str]] = {t: set() for t in tables}

    for t in tables:
        tinfo = sq_conn.execute(f'PRAGMA table_info("{t}")').fetchall()
        cols_map[t] = [str(r["name"]) for r in tinfo]
        pk_pairs = sorted(
            ((int(r["pk"]), str(r["name"])) for r in tinfo if int(r["pk"]) > 0),
            key=lambda x: x[0],
        )
        pks_map[t] = [name for _, name in pk_pairs]

        fks = sq_conn.execute(f'PRAGMA foreign_key_list("{t}")').fetchall()
        for fk in fks:
            parent = str(fk["table"])
            if parent in table_set and parent != t:
                deps[t].add(parent)
                dependents[parent].add(t)

    in_deg = {t: len(deps[t]) for t in tables}
    q = deque(sorted(t for t, d in in_deg.items() if d == 0))
    ordered: List[str] = []
    while q:
        cur = q.popleft()
        ordered.append(cur)
        for child in sorted(dependents[cur]):
            in_deg[child] -= 1
            if in_deg[child] == 0:
                q.append(child)

    # Append any cyclic tables deterministically if ever introduced
    for t in tables:
        if t not in ordered:
            ordered.append(t)
    return ordered, cols_map, pks_map


def compute_pk_digest(rows_pks: Sequence[Tuple[Any, ...]]) -> str:
    h = hashlib.sha256()
    for pk_tuple in sorted(tuple(str(x) for x in r) for r in rows_pks):
        h.update(json.dumps(pk_tuple, separators=(",", ":")).encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()[:16]


def inspect_sqlite_summary(
    sq_conn: sqlite3.Connection,
    ordered_tables: Sequence[str],
    cols_map: Dict[str, List[str]],
    pks_map: Dict[str, List[str]],
    path_pairs: Sequence[Tuple[str, str]],
) -> List[Dict[str, Any]]:
    report: List[Dict[str, Any]] = []
    for t in ordered_tables:
        cols = cols_map[t]
        pks = pks_map[t] or [cols[0]]
        col_sql = ", ".join(f'"{c}"' for c in cols)
        rows = sq_conn.execute(f'SELECT {col_sql} FROM "{t}"').fetchall()
        pk_idx = [cols.index(pk) for pk in pks]
        pk_tuples = [tuple(r[i] for i in pk_idx) for r in rows]
        rewrites = 0
        if path_pairs:
            for r in rows:
                _, rc = rewrite_row_values(cols, tuple(r), path_pairs)
                rewrites += rc
        report.append(
            {
                "table": t,
                "sqlite_rows": len(rows),
                "pk_cols": pks,
                "sqlite_pk_sha256": compute_pk_digest(pk_tuples),
                "path_rewrites": rewrites,
            }
        )
    return report


def migrate_and_verify_postgres(
    sq_conn: sqlite3.Connection,
    pg_url: str,
    ordered_tables: Sequence[str],
    cols_map: Dict[str, List[str]],
    pks_map: Dict[str, List[str]],
    path_pairs: Sequence[Tuple[str, str]],
    verify_only: bool = False,
    batch_size: int = 500,
) -> Tuple[bool, List[Dict[str, Any]]]:
    os.environ["VIDEEPO_DATABASE_URL"] = pg_url
    from app import db as vdp_db
    import psycopg

    if not verify_only:
        vdp_db.init_db()

    results: List[Dict[str, Any]] = []
    all_ok = True

    with psycopg.connect(pg_url, autocommit=False) as pg_conn:
        try:
            for t in ordered_tables:
                sq_cols = cols_map[t]
                pks = pks_map[t] or [sq_cols[0]]

                with pg_conn.cursor() as cur:
                    cur.execute(
                        """
                        SELECT column_name
                        FROM information_schema.columns
                        WHERE table_schema = 'public' AND table_name = %s
                        """,
                        (t,),
                    )
                    pg_col_set = {str(r[0]) for r in cur.fetchall()}

                common_cols = [c for c in sq_cols if c in pg_col_set]
                if not common_cols:
                    results.append(
                        {
                            "table": t,
                            "status": "MISSING_IN_PG",
                            "sqlite_rows": 0,
                            "pg_rows": 0,
                        }
                    )
                    all_ok = False
                    continue

                col_sql = ", ".join(f'"{c}"' for c in common_cols)
                sq_rows = sq_conn.execute(f'SELECT {col_sql} FROM "{t}"').fetchall()
                rewrites = 0

                if not verify_only and sq_rows:
                    pk_sql = ", ".join(f'"{pk}"' for pk in pks)
                    non_pks = [c for c in common_cols if c not in pks]
                    placeholders = ", ".join(["%s"] * len(common_cols))
                    if non_pks:
                        upd_sql = ", ".join(f'"{c}" = EXCLUDED."{c}"' for c in non_pks)
                        upsert_sql = (
                            f'INSERT INTO "{t}" ({col_sql}) VALUES ({placeholders}) '
                            f"ON CONFLICT ({pk_sql}) DO UPDATE SET {upd_sql}"
                        )
                    else:
                        upsert_sql = (
                            f'INSERT INTO "{t}" ({col_sql}) VALUES ({placeholders}) '
                            f"ON CONFLICT ({pk_sql}) DO NOTHING"
                        )

                    transformed_batch: List[Tuple[Any, ...]] = []
                    with pg_conn.cursor() as cur:
                        for r in sq_rows:
                            vals, rc = rewrite_row_values(common_cols, tuple(r), path_pairs)
                            rewrites += rc
                            transformed_batch.append(vals)
                            if len(transformed_batch) >= batch_size:
                                cur.executemany(upsert_sql, transformed_batch)
                                transformed_batch.clear()
                        if transformed_batch:
                            cur.executemany(upsert_sql, transformed_batch)

                # Independent verification readback from both engines
                pk_idx = [common_cols.index(pk) for pk in pks]
                sq_pks = [tuple(r[i] for i in pk_idx) for r in sq_rows]
                sq_digest = compute_pk_digest(sq_pks)

                pk_select = ", ".join(f'"{pk}"' for pk in pks)
                with pg_conn.cursor() as cur:
                    cur.execute(f'SELECT {pk_select} FROM "{t}"')
                    pg_pks = [tuple(r) for r in cur.fetchall()]
                pg_digest = compute_pk_digest(pg_pks)

                # Note: `users` table in fresh PG `init_db()` seeds `usr_admin`, which matches SQLite `usr_admin`
                matched = (len(sq_rows) == len(pg_pks)) and (sq_digest == pg_digest)
                if not matched:
                    all_ok = False
                results.append(
                    {
                        "table": t,
                        "sqlite_rows": len(sq_rows),
                        "pg_rows": len(pg_pks),
                        "sqlite_pk_sha256": sq_digest,
                        "pg_pk_sha256": pg_digest,
                        "path_rewrites": rewrites,
                        "status": "PASS" if matched else "MISMATCH",
                    }
                )

            if not verify_only:
                pg_conn.commit()
            else:
                pg_conn.rollback()
        except Exception:
            pg_conn.rollback()
            raise
        finally:
            vdp_db.close_pg_pool()

    return all_ok, results


def main() -> int:
    ap = argparse.ArgumentParser(description="Migrate & verify Videepo SQLite database into PostgreSQL.")
    ap.add_argument(
        "--sqlite-path",
        default=str(REPO_ROOT / "data" / "videepo.db"),
        help="Path to source SQLite videepo.db (opened read-only)",
    )
    ap.add_argument(
        "--postgres-url",
        default=os.environ.get("VIDEEPO_DATABASE_URL", ""),
        help="Target PostgreSQL connection URL (postgresql://user:pass@host:5432/videepo)",
    )
    ap.add_argument(
        "--path-map-json",
        default=os.environ.get("VIDEEPO_PATH_MAP", ""),
        help='Optional JSON prefix map, e.g. \'{"C:/Videepo/data": "/data/videepo"}\'',
    )
    ap.add_argument("--dry-run", action="store_true", help="Inspect SQLite schema/rows/digests without touching Postgres")
    ap.add_argument("--verify-only", action="store_true", help="Compare SQLite vs Postgres row counts & PK digests without writing")
    args = ap.parse_args()

    sq_path = Path(args.sqlite_path)
    path_pairs = parse_path_map(args.path_map_json)

    sq_conn = open_sqlite_readonly(sq_path)
    try:
        ordered_tables, cols_map, pks_map = discover_sqlite_schema_order(sq_conn)
        if args.dry_run:
            summary = inspect_sqlite_summary(sq_conn, ordered_tables, cols_map, pks_map, path_pairs)
            total_rows = sum(x["sqlite_rows"] for x in summary)
            total_rewrites = sum(x["path_rewrites"] for x in summary)
            print(f"=== DRY-RUN PREFLIGHT: {sq_path} ({len(summary)} tables, {total_rows} total rows, {total_rewrites} path rewrites) ===")
            print(f"{'Order':>5}  {'Table':<30} {'Rows':>8}  {'PK SHA-256':<18} {'Rewrites':>8}")
            print("-" * 78)
            for idx, item in enumerate(summary, start=1):
                print(
                    f"{idx:>5}  {item['table']:<30} {item['sqlite_rows']:>8}  "
                    f"{item['sqlite_pk_sha256']:<18} {item['path_rewrites']:>8}"
                )
            return 0

        if not args.postgres_url.strip():
            print("ERROR: --postgres-url (or VIDEEPO_DATABASE_URL) is required unless --dry-run is set.", file=sys.stderr)
            return 2

        ok, results = migrate_and_verify_postgres(
            sq_conn=sq_conn,
            pg_url=args.postgres_url.strip(),
            ordered_tables=ordered_tables,
            cols_map=cols_map,
            pks_map=pks_map,
            path_pairs=path_pairs,
            verify_only=bool(args.verify_only),
        )
        mode_lbl = "VERIFY-ONLY" if args.verify_only else "MIGRATE + VERIFY"
        print(f"=== {mode_lbl} REPORT ({'PASS' if ok else 'FAIL'}) ===")
        print(f"{'Table':<30} {'SQLite':>8} {'Postgres':>8}  {'SQLite SHA':<16} {'Postgres SHA':<16} {'Rewrites':>8}  {'Status'}")
        print("-" * 102)
        for r in results:
            print(
                f"{r['table']:<30} {r.get('sqlite_rows', 0):>8} {r.get('pg_rows', 0):>8}  "
                f"{r.get('sqlite_pk_sha256', '-'):<16} {r.get('pg_pk_sha256', '-'):<16} "
                f"{r.get('path_rewrites', 0):>8}  {r['status']}"
            )
        return 0 if ok else 1
    finally:
        sq_conn.close()


if __name__ == "__main__":
    raise SystemExit(main())
