"""Plain-language sentences generated from the numbers ("the generalist finished X % of unseen tracks").

Local purpose: every sentence here is a template filled from ``analysis.Analysis``; a sentence is
produced only when its numbers exist, and preliminary numbers (validation set, fewer seeds than
preregistered) are labelled as such. No result is ever typed by hand.

Global context: used for the README results block, the summary report and the paper's abstract
and results section, so the three always say the same thing.
"""

from __future__ import annotations

from collections import Counter

from .analysis import GROUP_NAMES, PHASE_LABELS
from .tables import ci, ci_points, pct, verdict


def _seeds(n: int) -> str:
    return f"{n} seed" + ("" if n == 1 else "s")


def _lc(label: str) -> str:
    """A run label inside a sentence: first letter lowercased unless the first word is an acronym (PQN, CEM);
    a label that is a participle phrase ("Trained on 1 track") gets a noun ("agent trained on 1 track")."""
    s = label if label[:2].isupper() else label[:1].lower() + label[1:]
    return "agent " + s if s.startswith("trained on") else s


def _set_phrase(s: str, n_tracks: int) -> str:
    if s == "test":
        return f"the {n_tracks:,} unseen test tracks"
    return (f"the {n_tracks:,} validation tracks (the development set used for decisions, so these numbers are "
            "preliminary; test tracks are read only after the recipe is frozen)")


def headline(an, detail: bool = True) -> list[str]:
    """Sentences on the main agent against its controls and baselines, and on the hypotheses."""
    s = an.primary_set
    if not s:
        return ["No model has been evaluated yet, so no result is available; every table below says so."]
    out = []
    key = "generalist" if an.summary("generalist", s) else ("generalist-pilot" if an.summary("generalist-pilot", s) else None)
    if key:
        g, lab = an.summary(key, s), an.config(key)["label"]
        out.append(f"The {_lc(lab)} ({_seeds(g['n_seeds'])}) finished {pct(g['finish'])} of {_set_phrase(s, g['n_tracks'])} "
                   f"(95 % CI {pct(g['finish_lo'])} to {pct(g['finish_hi'])}), with a success-weighted speed (SWS) of "
                   f"{ci(g['sws'], g['sws_lo'], g['sws_hi'])}; an SWS of 1.0 would mean finishing every track as fast as the scripted driver.")
        r = g["time_ratio_finished"]
        if r == r:
            out.append(f"On the tracks it finished, it needed {r:.2f} times the scripted driver's time "
                       f"({abs(r - 1) * 100:.1f} % {'more' if r > 1 else 'less'} time on average).")
        comps = []
        for other in ("blind", "size-1", "pqn", "baseline-untrained", "baseline-random"):
            o = an.summary(other, s)
            if not o:
                continue
            d = 100 * (g["finish"] - o["finish"])
            comps.append(f"{abs(d):.1f} percentage points {'more' if d >= 0 else 'fewer'} than the "
                         f"{_lc(an.config(other)['label'])} ({pct(o['finish'])}, {_seeds(o['n_seeds'])})")
        if comps:
            out.append("Its finish rate was " + "; ".join(comps) + ".")
    else:
        for other in ("baseline-scripted", "baseline-random", "baseline-untrained"):
            o = an.summary(other, s)
            if o:
                out.append(f"The {_lc(an.config(other)['label'])} finished {pct(o['finish'])} of {_set_phrase(s, o['n_tracks'])} "
                           f"(SWS {ci(o['sws'], o['sws_lo'], o['sws_hi'])}).")
        out.append("No trained agent has been evaluated yet.")
    tested = [h for h in an.hypotheses if h["tested"]]
    if tested:
        for h in tested:
            out.append(f"{h['id']}: {h['statement']}. Decision: **{h['decision']}**, estimate "
                       f"{ci(h['estimate'], h['lo'], h['hi'])} against a threshold of {h['threshold']}, Holm-adjusted p = "
                       f"{h['p_holm']:.4f}.")
    else:
        out += preliminary_hypotheses(an) if detail else hypotheses_brief(an)
    for t in an.specialists:
        p = t.get("generalist_slower_pct")
        if p == p and p is not None:
            n = {e["key"]: e["n_finished"] for e in t["entries"]}  # seeds averaged on each side (finished runs only)
            ng, ns = n.get("generalist", 0), n.get("specialist-" + t["track"], 0)
            single = "; a single run on each side, so no interval" if ng == 1 and ns == 1 else ""
            out.append(f"On campaign track {t['track']} the generalist (zero-shot, {_seeds(ng)}) was {abs(p):.1f} % "
                       f"{'slower' if p > 0 else 'faster'} than the specialist trained on that track ({_seeds(ns)}{single}).")
    return out


def _not_done(an) -> str:
    """Lead-in for the list of unfinished phases: says when training was paused, if it is."""
    return f"Training was paused on {an.paused['date']}; not done yet and postponed" if an.paused else "Not done yet"


def hypotheses_brief(an) -> list[str]:
    """One sentence on H1-H3 before their tests, for the paper's abstract and discussion; the Hypotheses
    section carries the full preliminary_hypotheses block."""
    if not an.hypotheses:
        return []
    groups = {"consistent with": [], "against": [], "includes": [], "not estimable": []}
    for h in an.hypotheses:
        groups[next(k for k in groups if k in h["reading"])].append(h["id"])
    words = {"consistent with": "consistent with {}", "against": "against {}",
             "includes": "inconclusive for {}", "not estimable": "{} not estimable yet"}
    parts = [words[k].format(" and ".join(v)) for k, v in groups.items() if v]
    done = (f" {_not_done(an)}: " + ", ".join(x.split(":")[0] for x in an.outstanding) + ".") if an.outstanding else ""
    return [f"Preliminary readings from the seeds so far, not the preregistered tests: {'; '.join(parts)}.{done}"]


def preliminary_hypotheses(an) -> list[str]:
    """Sentences on H1-H3 before their preregistered tests: what the seeds so far show, labelled preliminary,
    and what is not done yet (used by the README results block and the paper)."""
    if not an.hypotheses:
        return []
    have = {k: v for h in an.hypotheses for k, v in h["seeds"].items()}
    so_far = ", ".join(f"{GROUP_NAMES.get(k, k)} {v}" for k, v in have.items())
    out = [f"The preregistered tests of H1-H3 are not done yet: they need test results from 10 generalist seeds and 5 seeds each "
           f"of the blind control and the single-track ablation (so far: {so_far}). Preliminary readings from the seeds available, "
           f"not tests:"]
    for h in an.hypotheses:
        what = "SWS" if h["id"] == "H1" else "SWS difference, paired on the same tracks,"
        if h["estimate"] == h["estimate"]:
            out.append(f"{h['id']}: {h['statement']}. {what} {ci(h['estimate'], h['lo'], h['hi'])}; {h['reading']}.")
        else:
            out.append(f"{h['id']}: {h['statement']}. {h['reading'][:1].upper()}{h['reading'][1:]}.")
    r = an.h2_related
    if r:
        out.append(f"Exploratory and not H2 itself: specialists trained on one hand-made track each finished "
                   f"{pct(r['spec_finish_min'])} to {pct(r['spec_finish_max'])} of the unseen test tracks ({r['n_specialists']} runs, seed 1), "
                   f"against {pct(r['generalist_finish'])} for the generalist.")
    caveat = ("With one seed per configuration these intervals reflect only which tracks were sampled; seed-to-seed and "
              "checkpoint-to-checkpoint variation are not in them yet, so they can be too narrow.")
    if an.outstanding:
        caveat += f" {_not_done(an)}: " + "; ".join(an.outstanding) + "."
    out.append(caveat)
    return out


# ----------------------------------------------------------------------------- README: highlights, comparisons, to-do
def _range(xs: list[float]) -> str:
    """'a to b' for a list of shares (or the single value)."""
    lo, hi = min(xs), max(xs)
    return pct(lo) if lo == hi else f"{pct(lo)} to {pct(hi)}"


def highlights(an) -> tuple[list[str], list[str], str]:
    """The README's top summary: (what works, what does not work, caveat), each sentence filled from the analysis.

    Positive and negative results side by side, so the top of the README shows both; every line appears only when
    its numbers exist. The caveat says how preliminary the numbers are.
    """
    works, fails = [], []
    s = an.primary_set
    g = an.summary("generalist", s) if s else None
    if not g:
        return works, fails, "No trained agent has test results yet."
    ref = an.summary("baseline-scripted", s)
    works.append(f"On {_set_phrase(s, g['n_tracks'])} the generalist finished {pct(g['finish'])} (95 % CI {pct(g['finish_lo'])} "
                 f"to {pct(g['finish_hi'])}) with a success-weighted speed (SWS) of {ci(g['sws'], g['sws_lo'], g['sws_hi'])}; 1.0 "
                 "means the scripted driver's reference time on every track"
                 + (f" (the scripted driver itself scores {ref['sws']:.3f} in its official evaluation)." if ref else ".")
                 + (f" Where it finishes, it needs {g['time_ratio_finished']:.2f} times the scripted driver's time."
                    if g["time_ratio_finished"] == g["time_ratio_finished"] else ""))
    camp = an.summary("generalist", "campaign")
    gaps = [t["generalist_slower_pct"] for t in an.specialists if t.get("generalist_slower_pct") == t.get("generalist_slower_pct")
            and t.get("generalist_slower_pct") is not None]
    if camp:
        n = camp["n_tracks"]
        done = f"all {n}" if camp["finish"] == 1.0 else f"{pct(camp['finish'])} of the {n}"
        works.append(f"Zero-shot, it finished {done} hand-made campaign tracks, which no generalist trains on"
                     + (f"; it was {min(gaps):.1f} % to {max(gaps):.1f} % slower than the specialist trained on each of them "
                        "(one run each)." if gaps else "."))
    gap = next((p.get("gap") for p in an.size_curve if p["key"] == "generalist" and p.get("gap")), None)
    tr = an.summary("generalist", gap["own_set"]) if gap else None
    if tr and abs(gap["estimate"]) < 0.1:
        works.append(f"Its SWS on {tr['n_tracks']:,} of its own training tracks ({tr['sws']:.3f}) and on the unseen test tracks "
                     f"({g['sws']:.3f}) differ by {ci(gap['estimate'], gap['lo'], gap['hi'])}, less than the 0.1 SWS margin of "
                     "the preregistered H2 and H3, so there is no sign that it only memorised its training tracks.")
    tight = ((an.feature_rates or {}).get("oor_variants") or {}).get("generalist", {})
    if "long_jumps" in tight:
        v = tight["long_jumps"]
        works.append(f"On out-of-range tracks with longer jumps than in training it finished {pct(v['rate'])} "
                     f"(95 % CI {pct(v['lo'])} to {pct(v['hi'])}, {v['n_tracks']} tracks).")
    for h in an.hypotheses:
        if h["tested"] or h["estimate"] != h["estimate"] or h["id"] == "H1":
            continue
        line = (f"Preliminary {h['id']}, {h['statement'][:1].lower() + h['statement'][1:]}: SWS difference "
                f"{ci(h['estimate'], h['lo'], h['hi'])} on the same tracks, against a margin of {h['threshold']}.")
        (works if h["lo"] > h["threshold"] else fails if h["hi"] < h["threshold"] else []).append(line)
    if g["n_unfinished"]:
        fails.append(f"It did not finish {pct(1 - g['finish'])} of the unseen test tracks; {pct(g['fell_share_unfinished'])} of the "
                     "runs it did not finish ended by falling off the road.")
    if "tight_turns" in tight:
        v = tight["tight_turns"]
        fails.append(f"On out-of-range tracks with tighter turns than any training track it finished only {pct(v['rate'])} "
                     f"(95 % CI {pct(v['lo'])} to {pct(v['hi'])}, {v['n_tracks']} tracks), against {pct(g['finish'])} on the test tracks.")
    one, own = an.summary("size-1", s), an.summary("size-1", "train_own")
    if one:
        fast = (f" finishes its own training track in {own['time_ratio_finished']:.2f} times the scripted driver's time but"
                if own and own["finish"] == 1 and own["time_ratio_finished"] == own["time_ratio_finished"] else "")
        fails.append(f"Trained on a single generated track instead of the whole pool, the same recipe{fast} finished "
                     f"{pct(one['finish'])} of the unseen test tracks ({_seeds(one['n_seeds'])}), against {pct(g['finish'])} for the "
                     "generalist.")
    specs = [an.summary(c["key"], s) for c in an.configs if c["experiment"] == "specialist" and not c["pilot"]]
    specs = [x for x in specs if x]
    if specs:
        fell = [x["fell_share_unfinished"] for x in specs if x["n_unfinished"]]
        fails.append(f"Specialists trained on one hand-made track each finished {_range([x['finish'] for x in specs])} of the "
                     f"unseen test tracks ({len(specs)} runs)"
                     + (f"; {_range(fell)} of the runs they did not finish ended by falling off the road." if fell else "."))
    spec = {"specialist-finetune": [an.summary(c["key"], s)["finish"] for c in an.configs
                                    if c["experiment"] == "specialist-finetune" and not c["pilot"] and an.summary(c["key"], s)]}
    ft = spec["specialist-finetune"]
    if ft:
        verb = "lowered" if max(ft) < g["finish"] else "raised" if min(ft) > g["finish"] else "changed"
        to = pct(ft[0]) if len(set(ft)) == 1 else f"between {pct(min(ft))} and {pct(max(ft))}"
        fails.append(f"Fine-tuning the generalist on one hand-made track {verb} its finish rate on the unseen test tracks from "
                     f"{pct(g['finish'])} to {to} ({len(ft)} runs).")
    trained = [an.summary(c["key"], s)["n_seeds"] for c in an.configs if not c["key"].startswith("baseline-") and an.summary(c["key"], s)]
    seeds = (f"{_seeds(max(trained))} per trained configuration" if min(trained) == max(trained)
             else f"{min(trained)} to {max(trained)} seeds per trained configuration")
    caveat = (f"Preliminary: {seeds}, so the intervals reflect only which tracks were sampled, not seed-to-seed variation; the "
              "preregistered tests of H1-H3 have not run yet."
              + (f" Training was paused on {an.paused['date']}." if an.paused else ""))
    return works, fails, caveat


def comparisons_plain(an) -> list[str]:
    """One plain-language sentence per comparison in ``an.cross_checks``: where the generalist is better or worse."""
    word = {"better": "higher", "worse": "lower", "no detectable difference": None}
    out = []
    for c in an.cross_checks:
        v_s = verdict(c["sws_diff"], c["sws_diff_lo"], c["sws_diff_hi"])
        v_f = verdict(c["finish_diff"], c["finish_diff_lo"], c["finish_diff_hi"])
        if v_s not in word or v_f not in word:
            continue
        sws = (f"{word[v_s]} SWS" if word[v_s] else "no detectable SWS difference") + \
              f" ({ci(c['sws_diff'], c['sws_diff_lo'], c['sws_diff_hi'])})"
        fin = ({"better": "finishes more tracks", "worse": "finishes fewer tracks"}.get(v_f, "no detectable difference in finish rate")
               + f" ({ci_points(c['finish_diff'], c['finish_diff_lo'], c['finish_diff_hi'])})")
        r = c["time_ratio_both_finished"]
        time = (f"; on the {c['n_both_finished']:,} tracks both finish it needs {r:.2f} times the {_lc(c['label_b'])}'s time"
                if r == r else "")
        out.append(f"Against the {_lc(c['label_b'])}: {sws}, {fin}{time}.")
    return out


def todo(res, an) -> list[str]:
    """README to-do: one unchecked item per phase of the run matrix that is not finished, with what is left to run."""
    out = []
    for ph, label in PHASE_LABELS.items():
        d = an.status_counts.get(ph)
        if not d or d.get("evaluated", 0) == sum(d.values()):
            continue
        left = Counter(r["label"] for r in res.runs + res.queued if r.get("phase") == ph and r["status"] != "evaluated")
        what = ", ".join(f"{k} × {n}" if n > 1 else k for k, n in left.items())
        out.append(f"- [ ] {label[:1].upper()}{label[1:]}: {d.get('evaluated', 0)} of {sum(d.values())} runs evaluated"
                   + (f"; still to run: {what}." if what else "."))
    return out
