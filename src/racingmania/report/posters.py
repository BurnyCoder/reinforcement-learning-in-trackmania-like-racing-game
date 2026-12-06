"""One-picture summaries of the whole project: an X/Twitter image and a NeurIPS-style poster (PNG only).

Local purpose:
- ``social``: a 1600 x 900 px image (16:9, the usual size of an image in an X post; e.g.
  https://www.ayrshare.com/docs/media-guidelines/x-twitter.md) with the question, a game screenshot, the
  primary metric of every main configuration with its 95 % interval, what works and what does not, and the caveat.
- ``poster``: a 140 cm x 90 cm landscape poster, the NeurIPS 2026 main-conference size
  (https://neurips.cc/Conferences/2026/PosterInstructions): title and author, then three columns that reuse the
  report's own diagrams and figures (system, network, protocol, scores, specialists, failures, run status) with
  short generated texts.

Global context: called by ``build.build_all`` after figures.py and diagrams.py, because the poster places their
PNG files. Both summaries are composites of raster images, so only PNG is written (an SVG would just wrap the
same pixels). Every number comes from the analysis (``analysis.Analysis``) or the result files; both functions
return None until the generalist has test results.
"""
from __future__ import annotations

import textwrap
from datetime import date
from pathlib import Path

import matplotlib.image as mpimg
import matplotlib.pyplot as plt

from ..utils.logging import get_logger
from . import narrative
from .figures import CAT_STYLE, INK, INK2, MUTED, SLOTS, SURFACE, _err
from .tables import ci, pct

log = get_logger(__name__)
REPO = "github.com/BurnyCoder/reinforcement-learning-in-trackmania-like-racing-game"
GAME = "burnycoder.github.io/reinforcement-learning-in-trackmania-like-racing-game"
AUTHOR = 'Libor "Burny" Burian · Hypercurious Lab'
TITLE = "Can one reinforcement-learning policy drive race tracks it has never seen?"


def _save_png(fig, out: Path, name: str, caption: str, dpi: int) -> dict:
    """PNG at the figure's exact size (no tight bounding box, so the pixel size is figsize x dpi)."""
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.png", dpi=dpi, facecolor=SURFACE)
    plt.close(fig)
    return {"name": name, "png": f"{name}.png", "caption": caption}


def _image(fig, rect, path: Path):
    """Place a PNG in ``rect`` (figure fraction), keeping its aspect ratio; returns False if the file is missing."""
    if not path.exists():
        return False
    ax = fig.add_axes(rect)
    ax.imshow(mpimg.imread(path))
    ax.axis("off")
    return True


def _rows(an, s: str) -> list[tuple[str, dict, str]]:
    """Configurations shown in the score chart: label, test summary, category; specialists as best and worst."""
    keys = ["generalist", "pqn", "blind", "size-1"]
    rows = [(an.config(k)["label"], an.summary(k, s), an.config(k)["category"]) for k in keys if an.config(k) and an.summary(k, s)]
    for exp, name in (("specialist", "specialist"), ("specialist-finetune", "fine-tuned specialist")):
        got = [(c, an.summary(c["key"], s)) for c in an.configs if c["experiment"] == exp and not c["pilot"] and an.summary(c["key"], s)]
        if got:
            best, worst = max(got, key=lambda x: x[1]["sws"]), min(got, key=lambda x: x[1]["sws"])
            rows.append((f"best {name} ({best[0]['track']})", best[1], "specialist"))
            if worst is not best:
                rows.append((f"worst {name} ({worst[0]['track']})", worst[1], "specialist"))
    rows += [(an.config(k)["label"], an.summary(k, s), "control") for k in ("baseline-untrained", "baseline-random")
             if an.config(k) and an.summary(k, s)]
    return rows


def _score_chart(ax, an, s: str, fontsize: float):
    """Test SWS with 95 % intervals and the finish rate per configuration; the scripted driver's 1.0 as a reference line."""
    rows = _rows(an, s)[::-1]
    for i, (label, v, cat) in enumerate(rows):
        colour, marker = CAT_STYLE.get(cat, CAT_STYLE["other"])
        ax.errorbar(v["sws"], i, xerr=_err(v["sws"], v["sws_lo"], v["sws_hi"]), fmt=marker, color=colour, ms=fontsize * 0.7,
                    capsize=3, lw=1.5)
        ax.annotate(f"{v['sws']:.2f} · {pct(v['finish'])} finished", (v["sws_hi"] if v["sws_hi"] == v["sws_hi"] else v["sws"], i), xytext=(6, 0),
                    textcoords="offset points", va="center", fontsize=fontsize * 0.85, color=INK2,
                    bbox=dict(boxstyle="square,pad=0.15", fc=SURFACE, ec="none"), zorder=3)  # the reference line passes behind
    ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=fontsize)
    ax.axvline(1.0, color=INK, lw=1.0)
    ax.set_ylim(-0.6, len(rows) + 0.1)  # headroom above the top row for the reference line's label
    ax.annotate("scripted driver = 1.0", (1.0, len(rows) - 0.35), xytext=(4, 0), textcoords="offset points", va="center",
                fontsize=fontsize * 0.8, color=INK2)
    ax.set_xlim(0, max(1.8, max(r[1]["sws_hi"] for r in rows if r[1]["sws_hi"] == r[1]["sws_hi"]) * 1.45))  # room for the labels
    ax.set_xlabel("success-weighted speed on unseen test tracks (SWS, 95 % CI); labels: SWS · finish rate", fontsize=fontsize * 0.9)
    ax.tick_params(axis="x", labelsize=fontsize * 0.85)
    ax.grid(axis="y", visible=False)


def _short_lines(an, s: str) -> tuple[list[str], list[str]]:
    """Short what-works / what-does-not lines for the X image (the README's HIGHLIGHTS block has the full sentences)."""
    g = an.summary("generalist", s)
    works = [f"Finishes {pct(g['finish'])} of {g['n_tracks']:,} unseen tracks"]
    if g["time_ratio_finished"] == g["time_ratio_finished"]:
        works.append(f"Needs {g['time_ratio_finished']:.2f} × the scripted driver's time where it finishes")
    hyp = {h["id"]: h for h in an.hypotheses if h["estimate"] == h["estimate"]}
    if "H3" in hyp:
        works.append(f"Seeing the road ahead: {hyp['H3']['estimate']:+.2f} SWS vs a blind agent")
    if "H2" in hyp:
        works.append(f"Many tracks vs one: {hyp['H2']['estimate']:+.2f} SWS")
    fails = []
    tight = ((an.feature_rates or {}).get("oor_variants") or {}).get("generalist", {}).get("tight_turns")
    if tight:
        fails.append(f"Tighter turns than in training: finishes only {pct(tight['rate'])}")
    spec = [an.summary(c["key"], s)["finish"] for c in an.configs if c["experiment"] == "specialist" and not c["pilot"]
            and an.summary(c["key"], s)]
    if spec:
        fails.append(f"Single-track specialists finish {narrative._range(spec)} of unseen tracks")
    return works, fails


# ----------------------------------------------------------------------------- X / Twitter image
def social(res, an, figs, out: Path) -> dict | None:
    s = "test"
    if not an.summary("generalist", s):
        return None
    n_train = (res.track_sets or {}).get("train", {}).get("kept")
    fig = plt.figure(figsize=(16, 9))
    fig.text(0.03, 0.93, TITLE, fontsize=24, weight="bold", color=INK, va="center")
    fig.text(0.03, 0.865, f"PPO trained on {n_train:,} generated tracks; scored on tracks it never saw, against a hand-written "
             "driver. RacingMania, an original browser racing game." if n_train else "RacingMania, an original browser racing game.",
             fontsize=13.5, color=INK2, va="center")
    _image(fig, [0.02, 0.33, 0.33, 0.48], res.paths.repo / "docs" / "images" / "game.png")
    ax = fig.add_axes([0.59, 0.33, 0.38, 0.47])
    _score_chart(ax, an, s, 12)
    works, fails = _short_lines(an, s)
    y = 0.25
    for line in works[:3]:
        fig.text(0.03, y, "✓ " + line, fontsize=16, color=SLOTS[5], va="center"); y -= 0.05
    y = 0.25
    for line in fails[:2]:
        fig.text(0.52, y, "✗ " + line, fontsize=16, color=SLOTS[7], va="center"); y -= 0.05
    caveat = narrative.highlights(an)[2].split(",")[0]  # "Preliminary: N seed(s) per trained configuration"
    fig.text(0.52, y - 0.01, f"{caveat}; preregistered tests pending.", fontsize=12, color=MUTED, va="center")
    fig.text(0.03, 0.055, f"Play: {GAME}", fontsize=12, color=INK2, va="center")
    fig.text(0.03, 0.025, f"Code, paper and data: {REPO}", fontsize=12, color=INK2, va="center")
    return _save_png(fig, out, "summary_social", "The whole project in one image for an X/Twitter post (1600 x 900 px): the "
                     "question, the game, the test-set SWS of each main configuration with 95 % intervals, and what works and "
                     "what does not; generated from the result files.", dpi=100)


# ----------------------------------------------------------------------------- NeurIPS poster
POSTER_W, POSTER_H = 140 / 2.54, 90 / 2.54  # inches: NeurIPS 2026 main conference, 140 cm x 90 cm landscape
BODY, HEAD = 22, 34  # font sizes (points at print size)


def _column(fig, x: float, w: float, top: float, bottom: float, items: list[tuple[str, object]]):
    """Lay out one poster column: ("head", text), ("text", text), ("bullets", [text]), ("image", path).

    Text heights follow the font size; images keep their aspect ratio and are scaled down together if the column
    would overflow.
    """
    pt = 1 / (POSTER_H * 72)  # one point as a fraction of the figure height
    chars = int(w * POSTER_W * 72 / (BODY * 0.52))  # approximate characters per line at the body size

    def lines(kind, val):
        if kind == "head":
            return [val], HEAD * 1.6
        text = val if kind == "text" else "\n".join("• " + v for v in val)
        out = [l for para in text.split("\n") for l in (textwrap.wrap(para, chars, subsequent_indent="  " if kind == "bullets" else "") or [""])]
        return out, BODY * 1.35

    fixed, imgs = 0.0, []
    for kind, val in items:
        if kind == "image":
            if Path(val).exists():
                h, wpx = mpimg.imread(val).shape[:2]
                imgs.append(w * (h / wpx) * (POSTER_W / POSTER_H))
        else:
            ls, step = lines(kind, val)
            fixed += len(ls) * step * pt + 10 * pt
    scale = min(1.0, max(0.2, (top - bottom - fixed - 12 * pt * len(imgs)) / max(sum(imgs), 1e-9)))
    y = top
    for kind, val in items:
        if kind == "image":
            path = Path(val)
            if not path.exists():
                continue
            h, wpx = mpimg.imread(path).shape[:2]
            ih = w * scale * (h / wpx) * (POSTER_W / POSTER_H)
            _image(fig, [x + w * (1 - scale) / 2, y - ih, w * scale, ih], path)
            y -= ih + 12 * pt
            continue
        ls, step = lines(kind, val)
        size, weight, colour = (HEAD, "bold", SLOTS[0]) if kind == "head" else (BODY, "normal", INK)
        for l in ls:
            fig.text(x, y - step * pt / 2, l, fontsize=size, weight=weight, color=colour, va="center")
            y -= step * pt
        y -= 10 * pt


def poster(res, an, figs, out: Path) -> dict | None:
    s = "test"
    g = an.summary("generalist", s)
    if not g:
        return None
    p = lambda key: out / figs[key]["png"] if figs.get(key) else out / "missing.png"
    n_train = (res.track_sets or {}).get("train", {}).get("kept")
    works, fails, caveat = narrative.highlights(an)
    hyps = [f"{h['id']}: {h['statement']}. Estimate {ci(h['estimate'], h['lo'], h['hi'])}; {h['reading']}."
            for h in an.hypotheses]
    todo = [x.removeprefix("- [ ] ").split(";")[0] for x in narrative.todo(res, an)]
    fig = plt.figure(figsize=(POSTER_W, POSTER_H))
    fig.patches.append(plt.Rectangle((0, 0.885), 1, 0.115, transform=fig.transFigure, color="#dbe8f8", zorder=-1))
    fig.text(0.015, 0.955, TITLE, fontsize=64, weight="bold", color=INK, va="center")
    fig.text(0.015, 0.915, f"{AUTHOR}    ·    {date.today().isoformat()}    ·    Play: {GAME}    ·    Code and paper: {REPO}",
             fontsize=28, color=INK2, va="center")
    col_w, gap, top, bottom = 0.315, 0.0175, 0.865, 0.03
    xs = [gap, 2 * gap + col_w, 3 * gap + 2 * col_w]
    _column(fig, xs[0], col_w, top, bottom, [
        ("head", "Question"),
        ("text", "Prior racing agents (TrackMania, Gran Turismo) are trained and tested on one or a handful of tracks. We ask "
                 "whether one policy trained with PPO on "
                 + (f"{n_train:,} procedurally generated tracks" if n_train else "procedurally generated tracks")
                 + " drives tracks it has never seen, how it compares with a hand-written driver, and which ingredients "
                   "(look-ahead, track diversity) matter. Hypotheses, metric and analysis were preregistered."),
        ("head", "Method: one physics for game and training"),
        ("image", p("diagram_system")),
        ("head", "Agent: actor-critic MLP, keyboard actions"),
        ("image", p("diagram_architecture")),
        ("head", "Learned by reinforcement learning alone"),
        ("text", "Reward: metres of progress along the road, nothing else. No human or scripted demonstrations, no imitation, "
                 "no hand-written driving rules in the policy. The agent observes its own motion and the road ahead as track "
                 "data, not pixels, and presses the same nine key combinations as a player. The scripted driver only "
                 "certifies tracks and sets the reference time of the score."),
        ("head", "What is new"),
        ("text", "A playable game and a training simulator sharing one tested physics implementation; a 3D car with suspension, "
                 "hills, banking and jumps; a preregistered test on held-out generated tracks with a scripted driver, a blind "
                 "control and a training-set-size ablation; physics exploits reported, not removed."),
    ])
    _column(fig, xs[1], col_w, top, bottom, [
        ("head", "Protocol: disjoint seeds, certified tracks"),
        ("image", p("diagram_protocol")),
        ("head", "Results on unseen test tracks"),
        ("image", p("sws_by_method")),
        ("head", "What works"),
        ("bullets", [w for w in works if not w.startswith("Preliminary H")]),  # the hypotheses have their own section
        ("head", "Preregistered hypotheses (preliminary readings)"),
        ("bullets", hyps),
    ])
    _column(fig, xs[2], col_w, top, bottom, [
        ("head", "Specialists vs the generalist (hand-made tracks)"),
        ("image", p("specialists_campaign")),
        ("head", "Where it fails"),
        ("image", p("finish_by_feature")),
        ("bullets", fails),
        ("head", "Status, limitations and next steps"),
        ("image", p("diagram_run_status")),
        ("bullets", [caveat] + todo),
    ])
    fig.text(0.015, 0.012, "Every number on this poster is generated from the result files by scripts/07_make_report.py.",
             fontsize=18, color=MUTED, va="center")
    return _save_png(fig, out, "summary_poster", "The whole project as a NeurIPS-style poster (140 cm x 90 cm landscape, the "
                     "NeurIPS 2026 main-conference size): question, method, protocol, results, failures and status, composed "
                     "of the report's own figures; generated from the result files.", dpi=60)


def make_all(res, an, figs, out: Path) -> dict:
    """Draw both summaries; a failing one is logged and skipped, never stopping the report."""
    done = {}
    for name, fn in (("summary_social", social), ("summary_poster", poster)):
        try:
            f = fn(res, an, figs, out)
        except Exception:
            log.exception("summary %s failed", name)
            f = None
        if f:
            done[name] = f
    return done
