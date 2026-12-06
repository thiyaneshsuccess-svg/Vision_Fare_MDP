#!/usr/bin/env python
"""Minimal local operator dashboard (M2 of the dashboard plan).

Serves one HTML page on loopback (127.0.0.1) and a JSON snapshot endpoint
built from the M1 read model. No charges, refunds, resolutions or dismissals
happen here: the page is read-only.

Usage:
    PYTHONPATH=src python scripts/serve_dashboard.py \\
        --events results/live-events.jsonl \\
        --ledger results/live-payments.jsonl \\
        --port 8790

The alerts panel reads the alert mirror (M3) when present and reports
"No pending alerts." otherwise.
"""

from __future__ import annotations

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from visionfare.operations.dashboard import (
    build_snapshot,
    load_alerts,
    load_events_merged,
    load_ledger,
    load_sessions_opened,
    to_public,
)

HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>MTC VisionFare - Operator Dashboard (read-only)</title>
<style>
  body { font-family: system-ui, sans-serif; margin: 24px; color: #1f2937; }
  h1 { margin: 0 0 4px; }
  .muted { color: #6b7280; font-size: 13px; }
  .kpis { display: flex; gap: 16px; flex-wrap: wrap; margin: 16px 0; }
  .kpi { border: 1px solid #e5e7eb; border-radius: 8px; padding: 12px 16px; min-width: 120px; }
  .kpi .label { font-size: 12px; color: #6b7280; }
  .kpi .value { font-size: 22px; font-weight: 600; }
  table { border-collapse: collapse; width: 100%; margin: 12px 0; }
  th, td { border: 1px solid #e5e7eb; padding: 6px 8px; text-align: left; font-size: 13px; }
  th { background: #f9fafb; }
  .notmeasured { color: #9ca3af; font-style: italic; }
  .privacy { border: 1px solid #fde68a; background: #fffbeb; padding: 10px 12px; border-radius: 6px; font-size: 13px; margin-top: 16px; }
  section { margin-top: 24px; }
</style>
</head>
<body>
<h1>Operator Dashboard</h1>
<p class="muted">Read-only. Counts and fares only - no faces, embeddings, track or session IDs. Loopback only.</p>
<div id="status" class="muted">Loading...</div>
<label class="muted" for="runFilter">Run filter: </label><select id="runFilter"><option value="">All runs</option></select>
<div class="kpis" id="kpis"></div>
<section><h2>Revenue by route</h2><table id="byroute"><thead><tr><th>Route</th><th>Boardings</th><th>Alightings</th><th>Charged</th><th>Revenue (minor)</th></tr></thead><tbody></tbody></table></section>
<section><h2>Revenue by stop</h2><table id="bystop"><thead><tr><th>Stop</th><th>Boardings</th><th>Alightings</th><th>Charged</th><th>Revenue (minor)</th></tr></thead><tbody></tbody></table></section>
<section><h2>By run (each doorway test)</h2><table id="byrun"><thead><tr><th>Run (video_id)</th><th>Boardings</th><th>Alightings</th><th>Charged</th><th>Revenue (minor)</th></tr></thead><tbody></tbody></table></section>
<section><h2>Alerts</h2><div id="alerts" class="muted">Loading alerts...</div></section>
<section><h2>Quality</h2><div id="quality" class="muted">Unmatched / ambiguous / expired: <span class="notmeasured">not measured</span> (M4 not implemented).</div></section>
<section><h2>Refunds</h2><table id="refunds"><thead><tr><th>Transaction</th><th>Original</th><th>Reason</th><th>Amount (minor)</th><th>Currency</th></tr></thead><tbody></tbody></table></section>
<section><h2>Events (every detection)</h2><table id="events"><thead><tr><th>Frame</th><th>Time (s)</th><th>Type</th><th>Status</th><th>Stop</th><th>Route</th></tr></thead><tbody></tbody></table><pre id="detail" style="background:#f9fafb;border:1px solid #e5e7eb;padding:10px;border-radius:6px;font-size:12px;white-space:pre-wrap;">Click an event row to see its details.</pre></section>
<div class="privacy">Privacy: this view shows counts, fares, routes, stops and alert kinds only. No face, crop, embedding, similarity, track ID or session ID is ever sent to it.</div>
<script>
function populateRuns(runs, selected) {
  const select = document.getElementById('runFilter');
  const current = (selected === undefined ? select.value : selected) || '';
  select.innerHTML = '<option value="">All runs</option>';
  (runs || []).forEach(run => {
    const opt = document.createElement('option');
    opt.value = run;
    opt.textContent = run;
    if (run === current) opt.selected = true;
    select.appendChild(opt);
  });
  if (current && !(runs || []).includes(current)) select.value = '';
}

async function load() {
  const runSelect = document.getElementById('runFilter');
  const selectedRun = runSelect.value;
  document.getElementById('kpis').innerHTML = '';
  document.querySelector('#byroute tbody').innerHTML = '';
  document.querySelector('#bystop tbody').innerHTML = '';
  document.querySelector('#byrun tbody').innerHTML = '';
  document.querySelector('#refunds tbody').innerHTML = '';
  document.querySelector('#events tbody').innerHTML = '';
  const alertsEl = document.getElementById('alerts');
  alertsEl.innerHTML = '';
  const url = selectedRun
    ? '/api/snapshot?run=' + encodeURIComponent(selectedRun)
    : '/api/snapshot';
  const res = await fetch(url);
  const s = await res.json();
  populateRuns(s.runs || [], selectedRun);
  document.getElementById('status').textContent =
    'Events: ' + s.events + '  Transactions: ' + s.transactions +
    (selectedRun ? '  Run: ' + selectedRun : '');
  const k = s.kpis;
  const sessionsLabel = selectedRun
    ? 'Journey sessions opened (this run)'
    : 'Journey sessions opened (all runs)';
  const kpis = [
    ['Accepted boardings', k.accepted_boarding],
    ['Accepted alightings', k.accepted_alighting],
    ['Charged journeys', k.charged_journeys],
    ['Pending alerts', k.pending_alerts],
    ['Held for review', k.held_minor === null ? 'not measured' : k.held_minor],
    [sessionsLabel, k.journeys_opened],
  ];
  const kpiBox = document.getElementById('kpis');
  kpis.forEach(([label, value]) => {
    const d = document.createElement('div');
    d.className = 'kpi';
    d.innerHTML = '<div class="label">' + label + '</div><div class="value">' + value + '</div>';
    kpiBox.appendChild(d);
  });
  const fill = (id, rows, key) => {
    const tbody = document.querySelector('#' + id + ' tbody');
    rows.forEach(r => {
      const tr = document.createElement('tr');
      tr.innerHTML = '<td>' + (r[key] === null ? '-' : r[key]) + '</td>' +
        '<td>' + r.boarding + '</td><td>' + r.alighting + '</td>' +
        '<td>' + r.charged + '</td><td>' + r.revenue_minor + '</td>';
      tbody.appendChild(tr);
    });
  };
  fill('byroute', s.by_route, 'route_id');
  fill('bystop', s.by_stop, 'stop_id');
  fill('byrun', s.by_run, 'video_id');
  const rbody = document.querySelector('#refunds tbody');
  s.refunds.forEach(r => {
    const tr = document.createElement('tr');
    tr.innerHTML = '<td>' + r.transaction_id + '</td><td>' + (r.original_transaction_id || '-') + '</td>' +
      '<td>' + (r.reason || '-') + '</td><td>' + r.amount_minor + '</td><td>' + r.currency + '</td>';
    rbody.appendChild(tr);
  });
  if (s.alerts.length) {
    alertsEl.className = '';
    s.alerts.forEach(a => {
      const p = document.createElement('p');
      p.textContent = a.kind + ' at frame ' + a.frame_number + ' (' + a.event_id + ')';
      alertsEl.appendChild(p);
    });
  } else {
    alertsEl.textContent = 'No pending alerts.';
    alertsEl.className = 'muted';
  }
  const ebody = document.querySelector('#events tbody');
  (s.events_list || []).forEach(e => {
    const tr = document.createElement('tr');
    tr.style.cursor = 'pointer';
    tr.innerHTML = '<td>' + e.frame_number + '</td><td>' + e.timestamp_seconds + '</td>' +
      '<td>' + e.event_type + '</td><td>' + e.validation_status + '</td>' +
      '<td>' + (e.stop_id || '-') + '</td><td>' + (e.route_id || '-') + '</td>';
    tr.addEventListener('click', () => {
      document.getElementById('detail').textContent = JSON.stringify(e, null, 2);
    });
    ebody.appendChild(tr);
  });
}

let _refreshTimer = null;
function startRefresh() {
  if (_refreshTimer) return;
  _refreshTimer = setInterval(() => { load().catch(() => {}); }, 5000);
}
function stopRefresh() {
  if (_refreshTimer) { clearInterval(_refreshTimer); _refreshTimer = null; }
}
document.getElementById('runFilter').addEventListener('change', () => {
  load().catch(e => { document.getElementById('status').textContent = 'Error: ' + e; });
});
load().then(() => startRefresh()).catch(e => { document.getElementById('status').textContent = 'Error: ' + e; });
</script>
</body>
</html>
"""


def _filter_by_run(items, run_filter):
    if not run_filter:
        return items
    return tuple(item for item in items if getattr(item, "video_id", None) == run_filter)


def build_snapshot_payload(events_path, ledger_path, db_path=None, run_filter=None):
    if events_path is not None:
        events_path = Path(events_path)
    all_events = load_events_merged(events_path, db_path)
    runs = sorted({e.video_id for e in all_events})
    events = _filter_by_run(all_events, run_filter)
    try:
        all_transactions = load_ledger(ledger_path)
    except Exception as exc:  # noqa: BLE001
        all_transactions = ()
        ledger_error = str(exc)
    else:
        ledger_error = None
    transactions = _filter_by_run(all_transactions, run_filter)
    alerts_path = (
        events_path.with_name("live-alerts.jsonl")
        if events_path is not None
        else Path("results/live-alerts.jsonl")
    )
    if not alerts_path.is_file():
        alerts_path = Path("results/live-alerts.jsonl")
    try:
        all_alerts = load_alerts(alerts_path)
    except Exception:  # noqa: BLE001
        all_alerts = ()
    alerts = _filter_by_run(all_alerts, run_filter)
    sessions_opened = load_sessions_opened(events_path, run_filter)
    snapshot = build_snapshot(events, transactions, alerts, sessions_opened=sessions_opened)
    payload = {
        "runs": runs,
        "events": snapshot.events,
        "transactions": snapshot.transactions,
        "kpis": {
            "accepted_boarding": snapshot.kpis.accepted_boarding,
            "accepted_alighting": snapshot.kpis.accepted_alighting,
            "charged_journeys": snapshot.kpis.charged_journeys,
            "pending_alerts": snapshot.kpis.pending_alerts,
            "held_minor": snapshot.kpis.held_minor,
            "journeys_opened": snapshot.kpis.journeys_opened,
            "revenue_minor_by_currency": snapshot.kpis.revenue_minor_by_currency,
        },
        "by_route": [dict(r) for r in snapshot.by_route],
        "by_stop": [dict(r) for r in snapshot.by_stop],
        "by_day": [dict(r) for r in snapshot.by_day],
        "by_run": [dict(r) for r in snapshot.by_run],
        "quality": {
            "unmatched": snapshot.quality.unmatched,
            "ambiguous": snapshot.quality.ambiguous,
            "expired": snapshot.quality.expired,
            "available": snapshot.quality.available,
        },
        "alerts": [dict(a) for a in snapshot.alerts],
        "refunds": [dict(r) for r in snapshot.refunds],
        "events_list": [
            {
                "event_id": e.event_id,
                "video_id": e.video_id,
                "camera_id": e.camera_id,
                "event_type": e.event_type,
                "frame_number": e.frame_number,
                "timestamp_seconds": e.timestamp_seconds,
                "validation_status": e.validation_status,
                "confidence": e.confidence,
                "reason_codes": list(e.reason_codes),
                "bus_id": e.bus_id,
                "route_id": e.route_id,
                "trip_id": e.trip_id,
                "stop_id": e.stop_id,
            }
            for e in events
        ],
        "to_public": to_public(snapshot),
    }
    if ledger_error:
        payload["ledger_error"] = ledger_error
    return payload


class Handler(BaseHTTPRequestHandler):
    def __init__(self, *args, events_path=None, ledger_path=None, db_path=None, **kwargs):
        self.events_path = events_path
        self.ledger_path = ledger_path
        self.db_path = db_path
        super().__init__(*args, **kwargs)

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path == "/" or parsed.path == "/index.html":
            body = HTML.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif parsed.path == "/api/snapshot":
            params = parse_qs(parsed.query)
            run_filter = params.get("run", params.get("run_filter", [None]))[0]
            if run_filter == "":
                run_filter = None
            payload = build_snapshot_payload(
                self.events_path, self.ledger_path, self.db_path, run_filter=run_filter
            )
            body = json.dumps(payload, sort_keys=True).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_response(404)
            self.end_headers()

    def log_message(self, *args):
        return


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--events", default="results/live-events.jsonl")
    parser.add_argument("--ledger", default="results/live-payments.jsonl")
    parser.add_argument("--db", default=None)
    parser.add_argument("--port", type=int, default=8790)
    parser.add_argument("--host", default="127.0.0.1")
    args = parser.parse_args()

    events_path = Path(args.events)
    ledger_path = Path(args.ledger)
    db_path = Path(args.db) if args.db else None

    def handler_factory(*h_args, **h_kwargs):
        return Handler(
            *h_args,
            events_path=events_path,
            ledger_path=ledger_path,
            db_path=db_path,
            **h_kwargs,
        )

    server = ThreadingHTTPServer((args.host, args.port), handler_factory)
    print(f"dashboard: http://{args.host}:{args.port}/  (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
