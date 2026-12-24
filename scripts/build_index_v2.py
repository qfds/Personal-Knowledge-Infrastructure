#!/usr/bin/env python3
"""Thin driver for the v2 index build (spec v3 S1-19, contract Appendix).

Calls POST /api/v1/admin/build {"target_version": "v2"}, then polls
GET /api/v1/admin/build/{build_id} until the status is ready/failed
(switched is also accepted as success). Prints the integrity report and
exits 0 only on ready/switched.

The heavy work (manifest, build from canonical JSON, catch-up loop,
pre-switch integrity check) lives in the API process
(backend/app/build_index.py, parent-owned). This driver never writes PG
or Qdrant directly, never touches v1 rows/points, and never switches the
pointer -- the switch is a separate explicit step after the integrity
output is reviewed.

Stdlib only (urllib) so it runs under a bare embeddable Python on dell.
API base from KB_API_BASE (default http://127.0.0.1:8000), token from
KB_API_TOKEN. The token is never printed and never logged.

Exit codes: 0 build ready (or already switched); 1 build failed, HTTP
error, or polling timed out.
"""
import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request

TERMINAL_OK = ("ready", "switched")
TERMINAL_FAIL = ("failed",)
POLL_STATUSES = ("building", "verifying")


def _request(api_base, token, method, path, body=None):
    url = api_base.rstrip("/") + path
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(url, data=data, method=method)
    req.add_header("Content-Type", "application/json")
    # The Authorization header value is never printed or logged.
    req.add_header("Authorization", "Bearer " + token)
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", "replace")[:500]
        raise RuntimeError(f"HTTP {e.code} on {method} {path}: {detail}") from e
    except urllib.error.URLError as e:
        raise RuntimeError(f"request to {method} {path} failed: {e}") from e


def trigger_build(api_base, token, target_version):
    status, payload = _request(api_base, token, "POST", "/api/v1/admin/build",
                               {"target_version": target_version})
    if status not in (200, 201, 202):
        raise RuntimeError(f"trigger build returned HTTP {status}: {payload}")
    build_id = payload.get("build_id")
    if not build_id:
        raise RuntimeError(f"trigger build response has no build_id: {payload}")
    return build_id


def poll_build(api_base, token, build_id, poll_seconds, timeout_seconds):
    deadline = time.monotonic() + timeout_seconds
    while True:
        _status, payload = _request(
            api_base, token, "GET", f"/api/v1/admin/build/{build_id}")
        state = payload.get("status")
        if state in TERMINAL_OK:
            return payload
        if state in TERMINAL_FAIL:
            return payload
        if state not in POLL_STATUSES:
            raise RuntimeError(
                f"unexpected build status {state!r}: {payload}")
        if time.monotonic() >= deadline:
            raise RuntimeError(
                f"polling timed out after {timeout_seconds}s; last status: {state}")
        time.sleep(poll_seconds)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--api-base", default=None,
                    help="API base URL (default: $KB_API_BASE or http://127.0.0.1:8000)")
    ap.add_argument("--target-version", default="v2")
    ap.add_argument("--poll-seconds", type=float, default=10)
    ap.add_argument("--timeout-seconds", type=float, default=3600)
    args = ap.parse_args(argv)

    api_base = args.api_base or os.environ.get(
        "KB_API_BASE", "http://127.0.0.1:8000")
    token = os.environ.get("KB_API_TOKEN")
    if not token:
        print("FAIL: KB_API_TOKEN is not set.", file=sys.stderr)
        return 1
    try:
        build_id = trigger_build(api_base, token, args.target_version)
        print(f"BUILD_STARTED build_id={build_id} target={args.target_version}")
        final = poll_build(api_base, token, build_id,
                           args.poll_seconds, args.timeout_seconds)
    except RuntimeError as e:
        print(f"FAIL: {e}", file=sys.stderr)
        return 1

    print(json.dumps(final, indent=2, ensure_ascii=False))
    status = final.get("status")
    if status in TERMINAL_OK:
        print(f"BUILD_{status.upper()} build_id={build_id}")
        return 0
    print(f"BUILD_FAILED build_id={build_id} status={status}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
