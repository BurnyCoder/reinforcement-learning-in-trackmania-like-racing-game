"""Demonstration: record one trained policy's inputs and outputs at every step of one official run.

Usage (in WSL, GPU): uv run python scripts/15_io_example.py [--experiment generalist] [--seed 0] [--track campaign-04]

Global context: the README and the report show one concrete example of what a policy sees and does
(``report/figures.py``, ``io_example``). This script re-runs the policy's official campaign evaluation exactly as
``runs.evaluate_run`` did it (same five-track batch, device, ``torch.compile`` and most probable action; official
evaluation is deterministic per batch, AGENTS.md) and wraps the policy in a recorder. On the chosen track it logs,
at every agent step: the look-ahead centreline points in the car's frame (the observation's window, in metres),
the policy's probabilities for the three steering and three pedal keys, the keys it takes, the keys the scripted
driver would press in the same state (computed without stepping), the speed and the progress along the road. The
recorder only reads the environment, so the run itself is unchanged; the script checks this by comparing the
run's end tick and end reason with ``results/<run>/eval_campaign.csv``. Campaign tracks are not protected, so no
test track is read. Output: ``results/demos/io-example/<run>_<track>.json`` (format in docs/formats.md); it is a
demonstration, not a scored run (no run.json).
"""
import argparse
import csv
import json

import torch

import _common  # noqa: F401

from racingmania.baselines import _Scripted
from racingmania.env import obs as O
from racingmania.eval.evaluator import evaluate
from racingmania.runs import eval_tracks, load_experiment, load_policy, run_id, vehicle_for
from racingmania.tracks.build_sets import load_tuned
from racingmania.utils.paths import RESULTS_DIR

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--experiment", default="generalist")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--track", default="campaign-04", help="campaign track to record (clips 2 and 7 of the README use campaign-04)")
a = ap.parse_args()

rid = run_id(a.experiment, a.seed)
_, agent, norm, env_cfg = load_policy(a.experiment, a.seed, device="cuda")
cfg = vehicle_for(load_experiment(a.experiment))
tb, _ = eval_tracks("campaign")
ti = tb.names.index(a.track)
k = env_cfg.window_k
start = O.obs_size(k) - 7 * k  # the window (3k points, 3k left vectors, k gap flags) closes the observation (env/obs.py)
scripted = _Scripted(load_tuned())
steps = []


def recorder(env):
    """The official policy (most probable action, as runs.load_policy) plus read-only recording on track ``ti``."""
    with torch.no_grad():
        x = norm(env.observe().float())
        action = agent.act(x, deterministic=True)[1]
        if not bool(env.rules.finished[ti] | env.rules.out[ti]):
            steer_logits, pedal_logits = agent.logits_for_export(x[ti:ti + 1])
            ref = int(scripted(env)[ti])
            act = int(action[ti])
            win = (env.observe().float()[ti, start:start + 3 * k].view(k, 3) / O.POS_SCALE).cpu()
            steps.append({"t": round(float(env.rules.ticks[ti]) * cfg.dt, 3), "s": round(float(env.rules.s[ti]), 2),
                          "speed": round(float(torch.linalg.norm(env.car.vel[ti])), 3),
                          "window": [[round(float(v), 2) for v in p] for p in win],
                          "p_steer": [round(float(v), 4) for v in torch.softmax(steer_logits[0], 0)],
                          "p_pedal": [round(float(v), 4) for v in torch.softmax(pedal_logits[0], 0)],
                          "action": [act // 3, act % 3], "scripted": [ref // 3, ref % 3]})
    return action


rows = evaluate(recorder, cfg, tb, device="cuda", env_cfg=env_cfg, compile=True)
row = rows[ti]
with open(RESULTS_DIR / rid / "eval_campaign.csv", newline="", encoding="utf-8") as fh:
    official = next(r for r in csv.DictReader(fh) if r["track"] == a.track)
same = int(official["ticks"]) == row["ticks"] and official["end"] == row["end"]
print(f"{rid} on {a.track}: {row['end']} after {row['time']:.2f} s ({row['ticks']} ticks); official: {official['end']} after "
      f"{official['ticks']} ticks; same run: {same}; {len(steps)} steps recorded", flush=True)
assert same, "the recorded run differs from the official evaluation; not writing the demo file"
refs = [{"label": "scripted driver (reference)", "run": "baselines/scripted/seed0", "role": "reference"}]
if a.track == "campaign-04":  # README clip 7: the campaign-01 specialist falls off this track
    refs.append({"label": "specialist trained on campaign-01 (clip 7)", "run": "specialist-campaign-01/seed0", "role": "specialist"})
out = RESULTS_DIR / "demos" / "io-example" / f"{rid.replace('/', '-')}_{a.track}.json"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps({
    "what": "inputs and outputs of one official evaluation run, recorded at every agent step (a demonstration, not scored)",
    "run": rid, "track": a.track, "scored": False, "dt_step": cfg.dt * cfg.ticks_per_action, "window_k": k,
    "stride_m": O.WINDOW_STRIDE * 2, "frame": "car frame: x ahead, y up, z right (metres)",
    "keys": {"steer": ["left", "none", "right"], "pedal": ["gas", "coast", "brake"]},
    "official": {"finished": int(official["finished"]), "ticks": int(official["ticks"]), "end": official["end"]},
    "matches_official": same, "reference_runs": refs, "steps": steps}, separators=(",", ":")), encoding="utf-8")
print("written:", out)
