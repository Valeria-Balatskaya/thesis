#!/usr/bin/env python
# scripts/chain_e2.py
# E2 chain (docs/research_plan.md deviation 9). Stages run one at a time, each under scripts/guarded.py, and append
# one line to output/logs/owner_forensics/status.txt when they start / finish. It does not wait for anyone.
# It PAUSES (status line "PAUSED: <reason>", exit 2, file e2_PAUSED) only if: a sanity control fails, the guarded
# runner gives up (2 restarts), free disk < 10 GB, or a stage's projection would pass the deadline. A false claim in
# the nulls is recorded and the run continues. Restartable: finished steps are in e2_state.json, every test script is
# resumable per photo.
#
# Stages: S0 sanity (final defender, 6 photos/victim) -> S1 nulls (1,000 photos, 4 victims) -> S2 positives (10-photo
# timing probe per victim, 150 photos or 100 if the projection is > 4 days) -> S3 E3 -> S4 E4 -> S5 A4 (40 photos)
# -> S6 A1/A2 at 60 photos per victim, only what fits before the deadline.
#   caffeinate -dims .venv/bin/python scripts/chain_e2.py

import datetime as dt
import json
import os
import shutil
import subprocess
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
os.chdir(ROOT)
L = "output/logs/owner_forensics"
OF = "output/owner_forensics"
STATUS, STATE = f"{L}/status.txt", f"{L}/e2_state.json"
DEADLINE = dt.datetime(2026, 12, 11, 23, 59)
PY = ".venv/bin/python"
VICTIMS = ["ours_v3", "trustmark", "wam", "videoseal"]
N_POS = 150
POS_LIMIT_H = 96.0                                    # 4 days
os.makedirs(L, exist_ok=True)
state = json.load(open(STATE)) if os.path.exists(STATE) else {}


def save():
    json.dump(state, open(STATE, "w"), indent=1)


def status(step, st, extra=""):
    with open(STATUS, "a") as f:
        f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} | {step} | {st} | {extra}\n")


def pause(reason):
    status("E2 chain", f"PAUSED: {reason}", "")
    open(f"{L}/e2_PAUSED", "w").write(reason + "\n")
    sys.exit(2)


def check_disk():
    free = shutil.disk_usage(".").free / 1e9
    if free < 10:
        pause(f"free disk {free:.1f} GB < 10 GB")


def fits(est_h):
    return dt.datetime.now() + dt.timedelta(hours=est_h) <= DEADLINE


def guarded(name, csv, env, cmd, stall=25):
    e = dict(os.environ, **env)
    return subprocess.run([PY, "scripts/guarded.py", "--watch", csv, "--stall", str(stall), "--max-restarts", "2",
                           "--log", f"{L}/{name}.log", "--", PY, "-W", "ignore", *cmd], env=e).returncode


def step(key, label, csv, env, cmd, est_h, stall=25, optional=False):
    """Run one resumable job. Returns its duration in hours (None if skipped)."""
    if key in state:
        return state[key]["hours"]
    check_disk()
    if not fits(est_h):
        if optional:
            status(label, "skipped (would pass the deadline)", f"est {est_h:.1f} h")
            return None
        pause(f"projection for {label} ({est_h:.1f} h) passes {DEADLINE:%d %b %H:%M}")
    status(label, "start", f"est {est_h:.1f} h")
    t = time.time()
    rc = guarded("e2_" + key.replace("/", "_"), csv, env, cmd, stall)
    h = (time.time() - t) / 3600
    state[key] = {"rc": rc, "hours": h}
    save()
    if rc != 0:
        status(label, "FAILED", f"exit {rc} after {h:.1f} h")
        pause(f"{label}: guarded runner gave up or the job failed (exit {rc})")
    status(label, "done", f"exit 0, {h:.1f} h")
    return h


def log_has(path, text):
    return os.path.exists(path) and text in open(path, errors="ignore").read()


# S0 sanity controls on the final defence -------------------------------------------------------------------------
for v in VICTIMS:
    step(f"sanity/{v}", f"S0 sanity {v}", f"{OF}/sanity_final/{v}.csv",
         {"MODE": "sanity", "VICTIM": v, "OUT_DIR": f"{OF}/sanity_final"}, ["tests/test_owner_checks.py", "6"], 0.5)
    if not log_has(f"{L}/e2_sanity_{v}.log", "SANITY OK"):
        status(f"S0 sanity {v}", "FAILED", "a binding control fired")
        pause(f"sanity control failed for {v} (see {L}/e2_sanity_{v}.log)")

# S1 nulls ------------------------------------------------------------------------------------------------------
prev = 24.0
for v in VICTIMS:
    h = step(f"null/{v}", f"S1 null {v}", f"{OF}/e2_null/{v}.csv",
             {"MODE": "null", "VICTIM": v, "OUT_DIR": f"{OF}/e2_null", "ORDER": "seeded"},
             ["tests/test_owner_checks.py", "1000"], prev * 1.1)
    prev = h or prev
status("S1 nulls", "complete", "4 victims x 1,000 photos")

# S1b deviation 11: t of every null test with z >= 3 that was run before t was logged (cheap, resumable, report only)
for v in ("ours_v3", "trustmark"):
    step(f"fill_t/{v}", f"S1b t for z >= 3 null tests {v}", f"{OF}/e2_null/{v}_t_fill.csv", {"VICTIM": v},
         ["scripts/null_e2_fill_t.py", v], 0.5, stall=25)

# S2 positives: time the first 10 photos per victim, then decide 150 or 100 --------------------------------------
posenv = lambda v: {"VICTIM": v, "SET": "e2pos", "OUT_DIR": f"{OF}/e2_pos", "ORDER": "seeded"}
for v in VICTIMS:
    step(f"pos_probe/{v}", f"S2 positives probe {v} (photos 0-10)", f"{OF}/e2_pos/{v}.csv", posenv(v),
         ["tests/test_owner_forensics.py", "0", "10"], 1.0)
if "pos_n" not in state:
    proj = sum(state[f"pos_probe/{v}"]["hours"] for v in VICTIMS) * N_POS / 10
    state["pos_n"] = N_POS if proj <= POS_LIMIT_H else 100
    state["pos_projection_h"] = proj
    save()
    status("S2 positives", f"projection {proj:.1f} h for 4 x {N_POS} photos", f"-> {state['pos_n']} photos per victim"
           + ("" if state["pos_n"] == N_POS else " (over 4 days: reduced to 100, logged)"))
n_pos = state["pos_n"]
for v in VICTIMS:
    est = state[f"pos_probe/{v}"]["hours"] * (n_pos - 10) / 10
    step(f"pos/{v}", f"S2 positives {v} (photos 10-{n_pos})", f"{OF}/e2_pos/{v}.csv", posenv(v),
         ["tests/test_owner_forensics.py", "10", str(n_pos)], est)
status("S2 positives", "complete", f"4 victims x {n_pos} photos")

# S3 E3 wrong copy ------------------------------------------------------------------------------------------------
for v in VICTIMS:
    step(f"e3/{v}", f"S3 E3 {v}", f"{OF}/e2_copies/{v}.csv", {"VICTIM": v, "OUT_DIR": f"{OF}/e2_copies"},
         ["tests/test_owner_copies.py", "60"], 1.6)

# S4 E4 reproduction bundles --------------------------------------------------------------------------------------
if "e4" not in state:
    status("S4 E4 bundles", "start", "5 positive + 3 null bundles per victim, then verify")
    check_disk()
    out = f"{OF}/bundles"
    ok = True
    for v in VICTIMS:
        for extra in ([], ["--null"]):
            n = "3" if extra else "5"
            rc = subprocess.run([PY, "-W", "ignore", "scripts/owner_bundle.py", "make", out, "--set", "e2pos", "--victim", v,
                                 "--n", n, *extra], stdout=open(f"{L}/e4_make.log", "a"), stderr=subprocess.STDOUT).returncode
            ok &= rc == 0
    dirs = sorted(os.path.join(out, d) for d in os.listdir(out) if os.path.isdir(os.path.join(out, d)))
    rc = subprocess.run([PY, "-W", "ignore", "scripts/owner_bundle.py", "verify", *dirs],
                        stdout=open(f"{L}/e4_verify.log", "w"), stderr=subprocess.STDOUT).returncode
    state["e4"] = {"rc": rc, "hours": 0.0, "made_ok": ok, "n_bundles": len(dirs)}
    save()
    status("S4 E4 bundles", "done" if rc == 0 and ok else "FAILED (recorded, continuing)",
           f"{len(dirs)} bundles, verify exit {rc}")

# S4b deviation 11: fresh nulls on photos used nowhere before (1,000 for ours_v3, the first 300 for TrustMark), after the
# positives (and E3/E4), before A4. Same test script as the E2 nulls, set e2fresh, own output folder.
for v, n_f, est in (("ours_v3", 1000, 21.0), ("trustmark", 300, 7.0)):
    step(f"fresh/{v}", f"S4b fresh null {v} ({n_f} photos)", f"{OF}/e2_fresh/{v}.csv",
         {"MODE": "null", "VICTIM": v, "OUT_DIR": f"{OF}/e2_fresh", "ORDER": "seeded", "SET": "e2fresh"},
         ["tests/test_owner_checks.py", str(n_f)], est)

# S5 A4 on 40 photos per victim ----------------------------------------------------------------------------------
A4_EST = {"ours_v3": 12.0, "trustmark": 11.0, "wam": 14.0, "videoseal": 90.0}      # 40 photos; smoke test: ours 18.6 min/photo
ratios = []
for v in VICTIMS:
    key = f"a4/{v}"
    if key not in state:
        scale = sum(ratios) / len(ratios) if ratios else 1.0
        est = A4_EST[v] * scale
        avail = (DEADLINE - dt.datetime.now()).total_seconds() / 3600 - 1.0
        n = 40 if est <= avail else int(avail / (est / 40))
        if n < 20:
            pause(f"A4 {v}: only {avail:.1f} h left, {est:.1f} h needed for 40 photos (< 20 photos fit)")
        if n < 40:                                   # reduce instead of idling; logged (deviation 9 extension)
            status(f"S5 A4 {v}", f"reduced to {n} photos", f"projection {est:.1f} h for 40 photos > {avail:.1f} h available")
        state[f"a4_n/{v}"] = n
        save()
    n = state[f"a4_n/{v}"]
    h = step(key, f"S5 A4 {v} ({n} photos)", f"{OF}/e2_adaptive/a4_{v}.csv",
             {"ATTACK": "a4", "VICTIM": v, "OFFSET": "20", "OUT_DIR": f"{OF}/e2_adaptive", "A4_SET": "e2"},
             ["tests/test_owner_adaptive.py", str(n)], A4_EST[v] * (n / 40) * (sum(ratios) / len(ratios) if ratios else 1.0), stall=60)
    if h:
        ratios.append(h / (A4_EST[v] * n / 40))
status("S5 A4", "complete", "4 victims x 40 photos")

# S6 A1 / A2 at 60 photos per victim, only if time remains ---------------------------------------------------------
PILOT_H = {"a1": {"ours_v3": 1.0, "trustmark": 1.1, "wam": 2.0, "videoseal": 1.7},
           "a2": {"ours_v3": 0.75, "trustmark": 0.9, "wam": 0.95, "videoseal": 1.0}}
for atk in ("a1", "a2"):
    for v in VICTIMS:
        step(f"{atk}/{v}", f"S6 {atk.upper()} {v} (60 photos)", f"{OF}/e2_adaptive/{atk}_{v}.csv",
             {"ATTACK": atk, "VICTIM": v, "OFFSET": "20", "OUT_DIR": f"{OF}/e2_adaptive"},
             ["tests/test_owner_adaptive.py", "60"], PILOT_H[atk][v] * 3 * 1.1, stall=50, optional=True)
status("E2 chain", "CHAIN COMPLETE", "")
