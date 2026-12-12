from __future__ import annotations

import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from . import editor, records
from .jsonl_index import LineIndex, get_index

STATIC_DIR = Path(__file__).parent / "static"

_MUTATE_LOCK = threading.Lock()


class ApiError(Exception):
    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.message = message


class StudioHandler(BaseHTTPRequestHandler):
    root: Path
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: object) -> None:
        pass

    def _send_json(self, obj: object, status: int = 200) -> None:
        body = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_static(self, name: str) -> None:
        body = (STATIC_DIR / name).read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _query(self) -> tuple[str, dict[str, str]]:
        u = urlparse(self.path)
        return u.path, {k: v[0] for k, v in parse_qs(u.query).items()}

    def _safe_path(self, rel: str, for_write: bool = False) -> Path:
        if not rel:
            raise ApiError(400, "missing path")
        p = (self.root / rel).resolve()
        if not p.is_relative_to(self.root):
            raise ApiError(400, "path escapes root")
        if for_write and p.suffix != ".jsonl":
            raise ApiError(400, "only .jsonl files are editable")
        if not p.is_file():
            raise ApiError(404, f"not found: {rel}")
        return p

    def _line_no(self, q: dict[str, str], idx: LineIndex) -> int:
        try:
            i = int(q.get("i", ""))
        except ValueError:
            raise ApiError(400, "bad record index") from None
        if not 0 <= i < len(idx):
            raise ApiError(404, "record index out of range")
        return i

    def _int_param(self, q: dict[str, str], key: str, default: int) -> int:
        try:
            return int(q.get(key, default))
        except ValueError:
            raise ApiError(400, f"bad {key}") from None

    def _check_stale(self, q: dict[str, str], idx: LineIndex) -> None:
        m, s = q.get("mtime_ns"), q.get("size")
        if m is None or s is None:
            raise ApiError(400, "missing mtime_ns/size params")
        try:
            m_i, s_i = int(m), int(s)
        except ValueError:
            raise ApiError(400, "bad mtime_ns/size") from None
        if m_i != idx.stat.mtime_ns or s_i != idx.stat.size:
            raise ApiError(409, "file changed on disk; reload")

    def _fresh_stats(self, p: Path) -> dict[str, object]:
        idx = get_index(str(p))
        return {
            "ok": True,
            "total": len(idx),
            "mtime_ns": str(idx.stat.mtime_ns),
            "size": idx.stat.size,
        }

    def _read_body(self) -> bytes:
        try:
            n = int(self.headers.get("Content-Length", 0))
        except ValueError:
            raise ApiError(400, "bad Content-Length") from None
        return self.rfile.read(n)

    def do_GET(self) -> None:
        try:
            path, q = self._query()
            if path in ("/", "/index.html"):
                self._send_static("index.html")
            elif path == "/api/tree":
                self._send_json(self._tree())
            elif path == "/api/file":
                self._api_file(q)
            elif path == "/api/record":
                self._api_record(q)
            elif path == "/api/field":
                self._api_field(q)
            else:
                raise ApiError(404, "not found")
        except ApiError as e:
            self._send_json({"error": e.message}, e.status)
        except Exception as e:  # noqa: BLE001
            self._send_json({"error": f"internal error: {e}"}, 500)

    def do_PUT(self) -> None:
        try:
            path, q = self._query()
            if path != "/api/record":
                raise ApiError(404, "not found")
            p = self._safe_path(q.get("path", ""), for_write=True)
            try:
                rec = json.loads(self._read_body())
            except json.JSONDecodeError as e:
                raise ApiError(400, f"invalid JSON: {e}") from None
            if not isinstance(rec, dict):
                raise ApiError(400, "record must be a JSON object")
            with _MUTATE_LOCK:
                idx = get_index(str(p))
                i = self._line_no(q, idx)
                self._check_stale(q, idx)
                editor.splice_write(
                    idx, i, json.dumps(rec, ensure_ascii=False).encode()
                )
                self._send_json(self._fresh_stats(p))
        except ApiError as e:
            self._send_json({"error": e.message}, e.status)
        except Exception as e:  # noqa: BLE001
            self._send_json({"error": f"internal error: {e}"}, 500)

    def do_DELETE(self) -> None:
        try:
            path, q = self._query()
            if path != "/api/record":
                raise ApiError(404, "not found")
            p = self._safe_path(q.get("path", ""), for_write=True)
            with _MUTATE_LOCK:
                idx = get_index(str(p))
                i = self._line_no(q, idx)
                self._check_stale(q, idx)
                editor.splice_write(idx, i, None)
                self._send_json(self._fresh_stats(p))
        except ApiError as e:
            self._send_json({"error": e.message}, e.status)
        except Exception as e:  # noqa: BLE001
            self._send_json({"error": f"internal error: {e}"}, 500)

    def do_POST(self) -> None:
        try:
            path, q = self._query()
            if path == "/api/kto_label":
                self._api_kto_label(q)
            elif path == "/api/restore":
                p = self._safe_path(q.get("path", ""), for_write=True)
                with _MUTATE_LOCK:
                    editor.restore_backup(str(p))
                    self._send_json(self._fresh_stats(p))
            else:
                raise ApiError(404, "not found")
        except FileNotFoundError:
            self._send_json({"error": "no .bak to restore"}, 404)
        except ApiError as e:
            self._send_json({"error": e.message}, e.status)
        except Exception as e:  # noqa: BLE001
            self._send_json({"error": f"internal error: {e}"}, 500)

    def _api_kto_label(self, q: dict[str, str]) -> None:
        p = self._safe_path(q.get("path", ""), for_write=True)
        label = q.get("label")
        if label not in ("true", "false"):
            raise ApiError(400, "label must be true or false")
        with _MUTATE_LOCK:
            idx = get_index(str(p))
            i = self._line_no(q, idx)
            self._check_stale(q, idx)
            rec = records.parse_line(idx.read_line(i))
            if rec is None or "label" not in rec:
                raise ApiError(400, "not a KTO record")
            rec["label"] = label == "true"
            editor.splice_write(idx, i, json.dumps(rec, ensure_ascii=False).encode())
            self._send_json(self._fresh_stats(p))

    def _tree(self) -> dict[str, object]:
        files: list[dict[str, Any]] = []
        for dirpath, dirnames, filenames in os.walk(self.root):
            dirnames.sort()
            for name in sorted(filenames):
                if not (name.endswith(".jsonl") or name.endswith(".jsonl.gz")):
                    continue
                p = Path(dirpath) / name
                st = p.stat()
                files.append(
                    {
                        "path": str(p.relative_to(self.root)),
                        "size": st.st_size,
                        "mtime_ns": str(st.st_mtime_ns),
                        "readonly": name.endswith(".gz"),
                    }
                )
        files.sort(key=lambda f: f["path"])
        return {"root": str(self.root), "files": files}

    def _dialect(self, idx: LineIndex) -> str:
        first = records.parse_line(idx.read_line(0)) if len(idx) else None
        return records.detect_dialect(first)

    def _api_file(self, q: dict[str, str]) -> None:
        p = self._safe_path(q.get("path", ""))
        idx = get_index(str(p))
        start = max(0, self._int_param(q, "start", 0))
        count = min(self._int_param(q, "count", 200), 1000)
        dialect = self._dialect(idx)
        items = [
            records.summarize(i, idx.read_line(i), dialect)
            for i in range(start, min(start + count, len(idx)))
        ]
        self._send_json(
            {
                "path": q["path"],
                "dialect": dialect,
                "total": len(idx),
                "mtime_ns": str(idx.stat.mtime_ns),
                "size": idx.stat.size,
                "records": items,
            }
        )

    def _api_record(self, q: dict[str, str]) -> None:
        p = self._safe_path(q.get("path", ""))
        idx = get_index(str(p))
        i = self._line_no(q, idx)
        raw = idx.read_line(i)
        rec = records.parse_line(raw)
        if rec is None:
            self._send_json(
                {"index": i, "parse_error": True, "raw": raw.decode("utf-8", "replace")}
            )
            return
        body = rec if q.get("full") == "1" else records.cap_fields(rec)
        self._send_json({"index": i, "record": body, "bytes": len(raw)})

    def _api_field(self, q: dict[str, str]) -> None:
        p = self._safe_path(q.get("path", ""))
        idx = get_index(str(p))
        i = self._line_no(q, idx)
        rec = records.parse_line(idx.read_line(i))
        if rec is None:
            raise ApiError(400, "record is not valid JSON")
        try:
            value = records.resolve_pointer(rec, q.get("pointer", ""))
        except (KeyError, IndexError, ValueError, TypeError):
            raise ApiError(400, "bad pointer") from None
        if not isinstance(value, str):
            value = json.dumps(value)
        offset = max(0, self._int_param(q, "offset", 0))
        length = min(self._int_param(q, "length", 262144), 1 << 20)
        self._send_json(
            {
                "total": len(value),
                "offset": offset,
                "chunk": value[offset : offset + length],
            }
        )


def _clean_stale_tmp(root: Path) -> None:
    for p in root.rglob("*.jsonl.tmp.*"):
        p.unlink(missing_ok=True)


def make_server(root: Path, port: int = 0) -> ThreadingHTTPServer:
    resolved = root.resolve()
    _clean_stale_tmp(resolved)

    class Handler(StudioHandler):
        pass

    Handler.root = resolved
    return ThreadingHTTPServer(("127.0.0.1", port), Handler)
