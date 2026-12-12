"""Record one trial through the phyphox remote interface and save the CSV export (stdlib only).

Built from the official REST API description (https://phyphox.org/docs/remote-interface/,
openapi.yaml API 1.1.0) and the app source code. UNTESTED ON A REAL PHONE: it was only
tested against a local mock server (scripts/smoke_test.py). Try it once before the hackathon.

Setup: open the experiment in phyphox, menu -> "Allow remote access". The app shows the URL
(Android usually http://<ip>:8080, iPhone http://<ip> on port 80). Phone and laptop must be
on the same network; the phone's own hotspot is the most reliable option.
Keep phyphox in the foreground with the screen on: when the app is left (power button, app
switch), measurement and remote server stop. This script then stops with a clear error.

Examples:
  python scripts/phyphox_pull.py --url http://192.168.43.1:8080 --check
  python scripts/phyphox_pull.py --url http://192.168.43.1:8080 --subject s1 --label walk --trial 1 --duration 10 --delay 3

Steps: clear -> (countdown) -> start -> wait (checking the phone every second) -> stop ->
download /export?format=<CSV comma> -> data/raw/<subject>/<label>_<trial>.zip.
The format index is read from the phone's own web page (both apps list the formats there as
<option value="i">name</option>); fallback index 1 = "CSV (Comma, decimal point)" as in the
app source code and openapi.yaml. An existing file is never overwritten.
"""
from __future__ import annotations

import argparse
import io
import json
import re
import sys
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

TIMEOUT_S = 5.0          # control requests are tiny
EXPORT_TIMEOUT_S = 60.0  # the export of a long recording can take a while
PREFERRED_FORMAT = "CSV (Comma, decimal point)"
FALLBACK_FORMAT = 1      # index of PREFERRED_FORMAT in the app source (Android and iOS) and openapi.yaml


class PhyphoxError(RuntimeError):
    """Any problem talking to the phone, with a message that says what to check."""


def request(url: str, path: str, timeout: float = TIMEOUT_S) -> tuple[bytes, str]:
    """GET url+path and return (body, content type). Turns network errors into PhyphoxError."""
    full = url.rstrip("/") + path
    try:
        with urllib.request.urlopen(full, timeout=timeout) as resp:
            return resp.read(), resp.headers.get("Content-Type", "")
    except urllib.error.HTTPError as e:
        raise PhyphoxError(f"{full}: HTTP {e.code}. Is this the phyphox remote URL shown in the app?") from e
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        raise PhyphoxError(f"Cannot reach {full} ({e}). Check: remote access enabled in the app, phyphox in the "
                           "foreground with the screen on, same network as the phone, URL and port copied "
                           "from the app.") from e


def get_json(url: str, path: str) -> dict:
    body, _ = request(url, path)
    try:
        return json.loads(body.decode("utf-8"))
    except ValueError as e:
        raise PhyphoxError(f"{path}: expected JSON, got {body[:80]!r}") from e


def control(url: str, cmd: str) -> None:
    """/control?cmd=start|stop|clear answers {"result": true} on success."""
    answer = get_json(url, f"/control?cmd={cmd}")
    if answer.get("result") is not True:
        hint = " The phone refused to start (sensor missing or not ready?)." if cmd == "start" else ""
        raise PhyphoxError(f"control?cmd={cmd} returned {answer}.{hint}")


def export_formats(url: str) -> dict[int, str]:
    """{index: name} of the export formats, parsed from the phone's web interface page."""
    try:
        body, _ = request(url, "/")
    except PhyphoxError:
        return {}
    options = re.findall(r'<option value="(\d+)">\s*([^<]+?)\s*</option>', body.decode("utf-8", "replace"))
    return {int(i): name for i, name in options}


def choose_csv_format(url: str) -> int:
    """Index of 'CSV (Comma, decimal point)' as offered by this phone (any CSV as second choice)."""
    formats = export_formats(url)
    for i, name in formats.items():
        if name == PREFERRED_FORMAT:
            return i
    for i, name in formats.items():
        if name.startswith("CSV"):
            print(f"  note: '{PREFERRED_FORMAT}' not offered, using '{name}' (hackkit detects the dialect)")
            return i
    print(f"  note: could not read the format list, using index {FALLBACK_FORMAT} ({PREFERRED_FORMAT})")
    return FALLBACK_FORMAT


def check(url: str) -> int:
    """Print the experiment title, its export sets, the export formats and the measuring status."""
    config = get_json(url, "/config")
    print(f"Experiment: {config.get('localTitle') or config.get('title')}")
    for s in config.get("export", []):
        print(f"  export set '{s.get('set')}':")
        for src in s.get("sources", []):
            print(f"      {src.get('label')!r:40} <- buffer '{src.get('buffer')}'")
    names = [b.get("name") for b in config.get("buffers", [])]
    print(f"  all buffers: {', '.join(map(str, names))}")
    formats = export_formats(url)
    print("  export formats: " + (", ".join(f"{i}={n}" for i, n in formats.items()) or "could not be read"))
    status = get_json(url, "/get").get("status", {})
    print(f"  measuring: {status.get('measuring')}")
    return 0


def wait_while_measuring(url: str, duration: float) -> None:
    """Wait `duration` seconds, asking the phone once per second whether it is still measuring.

    If the phone stops answering or stops measuring early (app left, screen locked, timed run
    ended), raise an error instead of silently saving a short or empty recording.
    """
    start = time.monotonic()
    while (elapsed := time.monotonic() - start) < duration:
        time.sleep(min(1.0, duration - elapsed))
        try:
            status = get_json(url, "/get").get("status", {})
        except PhyphoxError as e:
            raise PhyphoxError(f"The phone stopped answering after {time.monotonic() - start:.1f} s of recording. "
                               "phyphox stops measuring and its remote server when the app leaves the foreground "
                               f"(power button, app switch). Keep the screen on and record again. ({e})") from e
        if status.get("measuring") is False and time.monotonic() - start < duration:
            raise PhyphoxError(f"The measurement stopped on the phone after {time.monotonic() - start:.1f} s "
                               "(stopped by hand, timed run set in the app, or app in the background). Record again.")


def record(url: str, out: Path, duration: float, delay: float, fmt: int | None = None) -> Path:
    """clear -> wait delay -> start -> wait duration -> stop -> export -> save zip."""
    if out.exists():
        raise PhyphoxError(f"{out} already exists. Use another --trial number or delete the file yourself.")
    fmt = choose_csv_format(url) if fmt is None else fmt
    control(url, "clear")
    for remaining in range(int(round(delay)), 0, -1):
        print(f"  starting in {remaining} ...", flush=True)
        time.sleep(1)
    control(url, "start")
    print(f"  recording {duration:g} s ...", flush=True)
    try:
        wait_while_measuring(url, duration)
    finally:
        try:
            control(url, "stop")
        except PhyphoxError:
            pass  # the phone may be gone; the error from waiting is the one to report
    body, ctype = request(url, f"/export?format={fmt}", timeout=EXPORT_TIMEOUT_S)
    # an invalid format still answers HTTP 200, but with a JSON error instead of a file
    if "json" in ctype or not body.startswith(b"PK"):
        raise PhyphoxError(f"Export failed (format {fmt}): {body[:200]!r}")
    with zipfile.ZipFile(io.BytesIO(body)) as zf:
        csvs = [n for n in zf.namelist() if n.endswith(".csv") and not n.startswith("meta/")]
        rows = {n: max(0, zf.read(n).count(b"\n") - 1) for n in csvs}
    if not csvs:
        raise PhyphoxError("The export is not a CSV zip (Excel format chosen?). Use a CSV format index.")
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".part")
    tmp.write_bytes(body)
    tmp.rename(out)  # rename at the end, so a crash never leaves a half-written .zip
    print(f"  saved {out} ({len(body) / 1024:.0f} kB): " + ", ".join(f"{n} {r} rows" for n, r in rows.items()))
    if max(rows.values()) == 0:
        print("  WARNING: the export contains no data rows. Was the right experiment open?")
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Record one trial via the phyphox remote interface.")
    p.add_argument("--url", required=True, help="address shown in the app, e.g. http://192.168.43.1:8080")
    p.add_argument("--check", action="store_true", help="only print the experiment's export sets, formats, buffers")
    p.add_argument("--subject")
    p.add_argument("--label")
    p.add_argument("--trial", help="trial number, e.g. 1 or 01 (kept as written in the file name)")
    p.add_argument("--duration", type=float, default=10.0, help="seconds to record")
    p.add_argument("--delay", type=float, default=3.0, help="countdown before start, seconds")
    p.add_argument("--root", default="data/raw")
    p.add_argument("--format", type=int, default=None,
                   help="export format index (default: find 'CSV (Comma, decimal point)' on the phone)")
    a = p.parse_args(argv)
    try:
        if a.check:
            return check(a.url)
        if not (a.subject and a.label and a.trial is not None):
            p.error("--subject, --label and --trial are required unless --check is given")
        if "_" in a.subject or "/" in a.subject or "/" in a.label or not a.trial.isalnum():
            p.error("subject must not contain '_' or '/', label must not contain '/', trial must be alphanumeric")
        out = Path(a.root) / a.subject / f"{a.label}_{a.trial}.zip"
        record(a.url, out, a.duration, a.delay, a.format)
        return 0
    except PhyphoxError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
