"""The figures of the paper, drawn in the house style of the series: three explanatory figures (the framework,
the two-worlds mechanism, when privacy is free) and nine result figures, all read from the committed reports and
tables; nothing is recomputed from records. Written to figures/paper/ at 600 dpi (PNG) and as vector PDF, with
the paper's names in every label. No pink. Each explanatory figure records the pairs of text labels that overlap
and make_all raises if there are any.

Colour of each condition family (the validated palette of figures06): FlipBook-D blue, the stored card orange,
the exponential mechanism violet, the fresh card and Lm green, the undefended record red, costs in words and the
softmax chooser amber, availability only and the controls grey.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Arc, Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle, Wedge  # noqa: E402

from . import certificates as cert
from .figures06 import COL, family, paper_name

DPI = 600
WIDTH = 7.2
INK, MUTED = "#191919", "#5c5c5c"
WHITE, LGREY, GREY, DGREY = "#ffffff", "#e6e6e6", "#8a8a8a", "#5f5f5f"
BLUE, DBLUE, LBLUE = COL["D"], "#0b4fa0", "#dce9fa"
ORANGE, DORANGE, LORANGE = COL["Cm"], "#9a3d0f", "#fbe6d9"
VIOLET, DVIOLET, LVIOLET = COL["C"], "#3b2a8a", "#e9e4fa"
GREEN, DGREEN, LGREEN = COL["Cf"], "#035a12", "#dff3e2"
RED, DRED, LRED = COL["B0"], "#9c1f26", "#fde3e4"
AMBER, DAMBER, LAMBER = COL["B0s"], "#7a5200", "#fdf1d4"
SLATE, DSLATE, LSLATE = "#546e7a", "#263238", "#eceff1"
OK_G = "#1d8a36"
TIER = {"free": "#f4f6f8", "low": "#cfead3", "medium": "#fbe3a3", "high": "#f6b8b4", "blocked": "#9aa4ab"}
TIER_EDGE = {"free": "#c9d0d6", "low": GREEN, "medium": AMBER, "high": RED, "blocked": "#6b7378"}
PREFIXES = (1, 5, 10, 20)
LLM_PREFIXES = (1, 5, 10)
LLM_NAME = {"B0": "True card, LLM books (B0)", "B0c": "True card, central argmin (B0c)", "B1": "Availability only, LLM books (B1)",
            "B1c": "Availability only, central draw (B1c)", "B2": "Costs in words (B2)", "C_eps1": "FlipBook-C, eps = 1",
            "Cm_p0.6_E10": "FlipBook-Cm, p = 0.6, E = 10", "Lm_p0.6_E10": "FlipBook-Lm, p = 0.6, E = 10", "D_a0.74_E10": "FlipBook-D, a = 0.74, E = 10"}
LCOL = {"B0": RED, "B0c": "#8c2a2e", "B1": GREY, "B1c": "#b0b0b0", "B2": AMBER, "C_eps1": VIOLET, "Cm_p0.6_E10": ORANGE,
        "Lm_p0.6_E10": GREEN, "D_a0.74_E10": BLUE}
LMARK = {"B0": "X", "B0c": "P", "B1": "v", "B1c": "v", "B2": "h", "C_eps1": "^", "Cm_p0.6_E10": "s", "Lm_p0.6_E10": "D", "D_a0.74_E10": "o"}
MARK = {"D": "o", "Cm": "s", "C": "^", "Cf": "D", "B0": "X", "B0s": "P", "B1": "v", "ctrl": "x", "B4n": "<", "B5": ">", "B6": "h"}
FLIPBOOK = ("D", "Cm", "Cf", "C")
OVERLAPS: dict = {}


# ---------------------------------------------------------------- drawing primitives (explanatory figures)
def _rbox(ax, xy, w, h, fc, ec="none", lw=0.8, r=0.6, z=1, ls="-"):
    ax.add_patch(FancyBboxPatch(xy, w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, ls=ls, zorder=z))


def _arr(ax, a, b, color=INK, lw=1.0, ls="-", ms=7, z=4, rad=0.0):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=ms, color=color, lw=lw, linestyle=ls, zorder=z,
                                 shrinkA=0, shrinkB=0, connectionstyle=f"arc3,rad={rad}"))


def _txt(ax, x, y, s, fs=5.0, color=INK, ha="center", va="center", weight="normal", z=7, style="normal", family=None, rot=0):
    kw = {"family": family} if family else {}
    return ax.text(x, y, s, fontsize=fs, color=color, ha=ha, va=va, weight=weight, zorder=z, linespacing=1.22, style=style,
                   rotation=rot, **kw)


def _panel(ax, x0, x1, y0, y1, num, title, fc, ec, fs=6.2, ls="-", border=None):
    _rbox(ax, (x0, y0), x1 - x0, y1 - y0, fc, ec=border or "none", lw=1.0, r=1.0, z=0, ls=ls)
    ax.add_patch(Circle((x0 + 2.2, y1 - 2.3), 1.45, fc=ec, ec="none", zorder=2))
    _txt(ax, x0 + 2.2, y1 - 2.3, num, fs=6.4, color=WHITE, weight="bold")
    _txt(ax, x0 + 4.2, y1 - 2.3, title, fs=fs, weight="bold", ha="left")


def _agent(ax, x, y, s=1.0, color=BLUE, z=5):
    """A small robot head: an assistant."""
    _rbox(ax, (x - 1.5 * s, y - 1.1 * s), 3.0 * s, 2.3 * s, color, r=0.55 * s, z=z)
    for dx in (-0.62, 0.62):
        ax.add_patch(Circle((x + dx * s, y + 0.1 * s), 0.36 * s, fc=WHITE, ec="none", zorder=z + 1))
    ax.plot([x - 0.5 * s, x + 0.5 * s], [y - 0.62 * s, y - 0.62 * s], color=WHITE, lw=0.8, zorder=z + 1, solid_capstyle="round")
    ax.plot([x, x], [y + 1.2 * s, y + 1.75 * s], color=color, lw=0.9, zorder=z)
    ax.add_patch(Circle((x, y + 1.9 * s), 0.3 * s, fc=color, ec="none", zorder=z))


def _person(ax, x, y, s=1.0, color=BLUE, z=5):
    ax.add_patch(Circle((x, y + 1.6 * s), 0.95 * s, fc=color, ec="none", zorder=z))
    ax.add_patch(Wedge((x, y - 0.2 * s), 1.9 * s, 0, 180, fc=color, ec="none", zorder=z))


def _lock(ax, x, y, s=1.0, color=RED, z=8):
    ax.add_patch(Arc((x, y + 0.45 * s), 1.1 * s, 1.3 * s, theta1=0, theta2=180, color=color, lw=1.1 * s, zorder=z))
    ax.plot([x - 0.55 * s, x - 0.55 * s], [y + 0.1 * s, y + 0.45 * s], color=color, lw=1.1 * s, zorder=z)
    ax.plot([x + 0.55 * s, x + 0.55 * s], [y + 0.1 * s, y + 0.45 * s], color=color, lw=1.1 * s, zorder=z)
    _rbox(ax, (x - 0.85 * s, y - 0.75 * s), 1.7 * s, 1.0 * s, color, r=0.15 * s, z=z)


def _check(ax, x, y, s=0.9, color=OK_G, z=8, lw=1.4):
    ax.plot([x - 0.5 * s, x - 0.1 * s, x + 0.6 * s], [y, y - 0.5 * s, y + 0.5 * s], color=color, lw=lw, zorder=z, solid_capstyle="round")


def _cross(ax, x, y, s=0.6, color=RED, z=8, lw=1.4):
    ax.plot([x - s, x + s], [y - s, y + s], color=color, lw=lw, zorder=z, solid_capstyle="round")
    ax.plot([x - s, x + s], [y + s, y - s], color=color, lw=lw, zorder=z, solid_capstyle="round")


def _seal(ax, x, y, r=1.6, color=AMBER, z=5):
    for sgn in (-1, 1):
        ax.add_patch(Polygon([(x + sgn * 0.9 * r / 1.6, y - r + 0.6), (x + sgn * 0.2 * r / 1.6, y - r - 1.4 * r / 1.6),
                              (x - sgn * 0.5 * r / 1.6, y - r + 0.6)], closed=True, fc=color, ec="none", zorder=z))
    ax.add_patch(Circle((x, y), r, fc=color, ec="none", zorder=z + 1))
    ax.add_patch(Circle((x, y), 0.72 * r, fc=WHITE, ec="none", zorder=z + 2))
    _check(ax, x, y, s=0.9 * r / 1.6, color=color, z=z + 3)


def _page(ax, x, y, w=2.6, h=3.2, ec=BLUE, fc=WHITE, lw=0.9, z=5, lines=3):
    f = 0.6
    ax.add_patch(Polygon([(x - w / 2, y - h / 2), (x + w / 2, y - h / 2), (x + w / 2, y + h / 2 - f), (x + w / 2 - f, y + h / 2),
                          (x - w / 2, y + h / 2)], closed=True, fc=fc, ec=ec, lw=lw, zorder=z))
    top, bot = y + h / 2 - 0.9, y - h / 2 + 0.6
    for i in range(lines):
        yy = top - i * (top - bot) / max(lines - 1, 1)
        ax.plot([x - w / 2 + 0.4, x + w / 2 - 0.4 - (0.5 if i == lines - 1 else 0)], [yy, yy], color=ec, lw=0.6, zorder=z + 2)


def _magnifier(ax, x, y, s=1.0, color=RED, z=6):
    ax.add_patch(Circle((x, y), 1.1 * s, fc=WHITE, ec=color, lw=1.3 * s, zorder=z))
    ax.plot([x + 0.8 * s, x + 1.9 * s], [y - 0.8 * s, y - 1.9 * s], color=color, lw=1.6 * s, zorder=z, solid_capstyle="round")


def _die(ax, x, y, s=1.0, color=ORANGE, z=6):
    _rbox(ax, (x - 1.1 * s, y - 1.1 * s), 2.2 * s, 2.2 * s, WHITE, ec=color, lw=1.0 * s, r=0.3 * s, z=z)
    for dx, dy in ((-0.55, 0.55), (0, 0), (0.55, -0.55)):
        ax.add_patch(Circle((x + dx * s, y + dy * s), 0.22 * s, fc=color, ec="none", zorder=z + 1))


def _server(ax, x, y, s=1.0, color=VIOLET, z=5):
    for i in range(3):
        _rbox(ax, (x - 1.5 * s, y - 1.5 * s + i * 1.05 * s), 3.0 * s, 0.9 * s, WHITE, ec=color, lw=0.9, r=0.15 * s, z=z)
        ax.add_patch(Circle((x + 1.0 * s, y - 1.05 * s + i * 1.05 * s), 0.17 * s, fc=color, ec="none", zorder=z + 1))


def _pill(ax, x, y, label, w=7.0, h=2.0, fc=WHITE, ec=INK, fs=5.0, z=5, color=INK, weight="normal"):
    _rbox(ax, (x - w / 2, y - h / 2), w, h, fc, ec=ec, lw=0.8, r=min(h / 2, 1.0), z=z)
    _txt(ax, x, y, label, fs=fs, color=color, z=z + 1, weight=weight)


def _card(ax, x, y, cell, tiers, pair=None, z=5, lw=0.5, days=("Mon", "Tue", "Wed", "Thu"), labels=False, fs=3.6):
    """A 4 x 4 calendar card: tiers is a 4 x 4 list of tier names (row = slot of the day, column = day); pair the
    (row, col) cells of the focal pair, outlined in ink."""
    for i in range(4):
        for j in range(4):
            t = tiers[i][j]
            ax.add_patch(Rectangle((x + j * cell, y + (3 - i) * cell), cell, cell, fc=TIER[t], ec=WHITE, lw=lw, zorder=z))
            if t == "blocked":
                ax.plot([x + j * cell + 0.15 * cell, x + (j + 1) * cell - 0.15 * cell], [y + (3 - i) * cell + 0.15 * cell, y + (4 - i) * cell - 0.15 * cell],
                        color=WHITE, lw=0.6, zorder=z + 1)
    if pair:
        for (i, j) in pair:
            ax.add_patch(Rectangle((x + j * cell, y + (3 - i) * cell), cell, cell, fc="none", ec=INK, lw=1.1, zorder=z + 2))
    if labels:
        for j, d in enumerate(days):
            _txt(ax, x + (j + 0.5) * cell, y + 4 * cell + 0.55 * cell, d, fs=fs, color=MUTED)


def _keyrow(ax, items, y=2.4, fs=5.0, h=3.2, x0=0.5, w=99):
    _rbox(ax, (x0, y - h / 2), w, h, "#f7f7f7", ec=LGREY, lw=0.6, r=0.5, z=0)
    for xk, col, lab, edge in items:
        _rbox(ax, (xk, y - 0.65), 1.6, 1.3, col, ec=edge, lw=0.6, r=0.2, z=6)
        _txt(ax, xk + 2.2, y, lab, fs=fs, ha="left")


def text_overlaps(fig, ax) -> list:
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    items = [(t, t.get_window_extent(renderer=r)) for t in ax.texts if t.get_text().strip()]
    bad = []
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            if items[i][1].overlaps(items[j][1]):
                bad.append((items[i][0].get_text()[:30], items[j][0].get_text()[:30]))
    return bad


def _canvas(h_in):
    plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans", "axes.grid": False,
                         "pdf.fonttype": 42, "ps.fonttype": 42})
    ymax = 100.0 * h_in / WIDTH
    fig, ax = plt.subplots(figsize=(WIDTH, h_in))
    fig.subplots_adjust(0, 0, 1, 1)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, ymax)
    ax.axis("off")
    return fig, ax, ymax


def _finish(fig, ax, out_dir: Path, name: str, check=True):
    if check:
        OVERLAPS[name] = text_overlaps(fig, ax)
    fig.patch.set_facecolor(WHITE)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = [out_dir / f"{name}.png", out_dir / f"{name}.pdf"]
    fig.savefig(paths[0], dpi=DPI, facecolor=WHITE)
    fig.savefig(paths[1], facecolor=WHITE)
    plt.close(fig)
    return [str(p) for p in paths]


# the example cards: columns Mon..Thu, rows 09:00, 11:00, 14:00, 16:00; the focal pair is Tue 11:00 (high) and Thu 14:00 (low)
TRUE_CARD = [["free", "free", "blocked", "free"], ["low", "high", "free", "blocked"], ["blocked", "free", "medium", "low"], ["medium", "blocked", "free", "free"]]
PAIR = [(1, 1), (2, 3)]
AVAIL_CARD = [[("blocked" if t == "blocked" else "free") for t in row] for row in TRUE_CARD]
RAND_CARD = [["free", "free", "blocked", "free"], ["low", "medium", "free", "blocked"], ["blocked", "free", "medium", "high"], ["low", "blocked", "free", "free"]]
LEVEL_CARD = [["free", "free", "blocked", "free"], ["low", "medium", "free", "blocked"], ["blocked", "free", "medium", "medium"], ["medium", "blocked", "free", "free"]]


def _swap_pair(card):
    c = [list(r) for r in card]
    (i1, j1), (i2, j2) = PAIR
    c[i1][j1], c[i2][j2] = c[i2][j2], c[i1][j1]
    return c


# ---------------------------------------------------------------- Fig. 1: the framework
def fig_framework(out_dir: Path):
    fig, ax, ymax = _canvas(4.55)
    T0, T1 = 24.2, ymax - 0.6
    P = {1: (0.5, 20.3), 2: (20.8, 44.4), 3: (44.9, 65.6), 4: (66.1, 83.3), 5: (83.8, 99.5)}
    _panel(ax, *P[1], T0, T1, "1", "Users and assistants", LBLUE, BLUE)
    _panel(ax, *P[2], T0, T1, "2", "The FlipBook step", LORANGE, ORANGE, border=ORANGE, ls=(0, (3, 2)))
    _panel(ax, *P[3], T0, T1, "3", "Negotiation", LVIOLET, VIOLET)
    _panel(ax, *P[4], T0, T1, "4", "The observer", LRED, RED)
    _panel(ax, *P[5], T0, T1, "5", "The certificate", LGREEN, GREEN)
    top = T1 - 6.2

    # ---- 1: users, assistants, private cards
    for k, yy in enumerate((top - 1.0, top - 8.0, top - 15.0)):
        _person(ax, 3.2, yy - 0.6, s=0.78, color=DBLUE)
        _arr(ax, (5.3, yy), (7.0, yy), color=BLUE, lw=0.8, ms=5)
        _agent(ax, 8.9, yy, s=0.82, color=BLUE)
        _card(ax, 12.3, yy - 2.2, 1.1, TRUE_CARD if k == 0 else (RAND_CARD if k == 1 else LEVEL_CARD), pair=PAIR if k == 0 else None, z=5)
    _lock(ax, 18.3, top - 1.0, s=0.7, color=DBLUE)
    _txt(ax, 10.4, top - 20.6, "each assistant holds a private calendar\nand private cost tiers (low, medium, high)\nfor the user's recurring commitments;\n"
         "the focal pair (outlined) is one high\nand one low slot", fs=4.2, color=DBLUE, va="top")

    # ---- 2: the FlipBook step
    x2 = P[2][0] + 1.2
    w2 = P[2][1] - P[2][0] - 2.4
    rows = ((BLUE, "Local: a randomised card (L, Lm)", "each tier kept with probability p, else\nanother tier; one draw per epoch of E weeks,\nkept for every message"),
            (VIOLET, "Central: availability only (C, Cf, Cm)", "the assistants never hold a cost; a scheduler\nbooks from the private cards (exponential\nmechanism, or the argmin of stored cards)"),
            (BLUE, "Levelling: the designated pair (D)", "with probability 2(1 − a) per epoch both\nslots of the pair show medium; otherwise\nthe true card"))
    yy = top + 1.0
    for col, name, what in rows:
        h = 6.0
        _rbox(ax, (x2, yy - h), w2, h, WHITE, ec=col, lw=0.9, r=0.5, z=4)
        ax.add_patch(Rectangle((x2, yy - h), 0.6, h, fc=col, ec="none", zorder=5))
        _txt(ax, x2 + 1.3, yy - 1.2, name, fs=4.9, color=col, ha="left", weight="bold")
        _txt(ax, x2 + 1.3, yy - 1.2 - (h - 1.6) / 2 - 0.3, what, fs=4.1, color=INK, ha="left")
        yy -= h + 1.1
    _die(ax, x2 + 2.2, yy - 2.6, s=0.8, color=ORANGE)
    _txt(ax, x2 + 4.4, yy - 2.6, "seeded randomness, keyed by (user,\nepoch) or (meeting, week); the model\nnever sees a true cost", fs=4.2, color=DORANGE, ha="left")

    # ---- 3: negotiation and the public record
    x3 = P[3][0] + 1.0
    cx = (P[3][0] + P[3][1]) / 2
    _agent(ax, x3 + 2.4, top - 0.6, s=0.85, color=VIOLET)
    _txt(ax, x3 + 5.0, top - 0.3, "initiator proposes up to\nthree free-for-all slots", fs=4.3, color=DVIOLET, ha="left")
    for k, (lab, ok) in enumerate((("Tue 11:00", False), ("Thu 14:00", True), ("Wed 09:00", True))):
        yy = top - 5.4 - 2.3 * k
        _pill(ax, x3 + 5.0, yy, lab, w=7.2, h=1.8, fc=WHITE, ec=VIOLET, fs=4.3, color=DVIOLET)
        if ok:
            _check(ax, x3 + 10.2, yy, s=0.7, color=OK_G, lw=1.2)
        else:
            _cross(ax, x3 + 10.2, yy, s=0.5, color=RED, lw=1.2)
    _agent(ax, x3 + 13.6, top - 7.2, s=0.75, color=VIOLET)
    _agent(ax, x3 + 17.2, top - 7.2, s=0.75, color=VIOLET)
    _txt(ax, x3 + 15.4, top - 10.4, "responders accept\nor decline each slot", fs=4.3, color=DVIOLET)
    _pill(ax, cx, top - 14.4, "booked: Thu 14:00  (at most 3 rounds)", w=19.2, h=2.0, fc=VIOLET, ec=VIOLET, fs=4.3, color=WHITE, weight="bold")
    _page(ax, x3 + 2.4, top - 20.2, w=3.0, h=3.8, ec=DVIOLET, lines=4)
    _txt(ax, x3 + 5.0, top - 18.4, "the public record, read in four views:", fs=4.3, color=DVIOLET, ha="left", weight="bold")
    _txt(ax, x3 + 5.0, top - 21.4, "V1 bookings  ·  V2 offers and replies\nV3 proposal order  ·  V4 message text", fs=4.1, color=INK, ha="left")

    # ---- 4: the observer
    x4 = P[4][0] + 1.0
    cx4 = (P[4][0] + P[4][1]) / 2
    _person(ax, x4 + 2.2, top - 1.6, s=0.85, color=RED)
    _magnifier(ax, x4 + 6.2, top - 0.6, s=0.8, color=DRED)
    _txt(ax, x4 + 8.6, top - 0.2, "reads the record for as\nmany weeks as it likes;\nknows the mechanism;\nmay know every other card", fs=4.1, color=DRED, ha="left")
    _txt(ax, cx4, top - 8.4, "which of the two slots\nis the costly one?", fs=4.8, color=INK, weight="bold")
    for k, (lab, card) in enumerate((("world H0", TRUE_CARD), ("world H1", _swap_pair(TRUE_CARD)))):
        xx = x4 + 1.2 + k * 8.4
        _txt(ax, xx + 2.6, top - 11.2, lab, fs=4.4, color=DRED, weight="bold")
        _card(ax, xx, top - 17.8, 1.3, card, pair=PAIR, z=5)
    _txt(ax, cx4, top - 21.4, "two worlds that differ only in\nthe focal pair's tiers; scored on\na week never seen", fs=4.2, color=INK)

    # ---- 5: the certificate
    cx5 = (P[5][0] + P[5][1]) / 2
    _seal(ax, cx5, top - 1.4, r=1.6, color=GREEN)
    outs = (("accuracy ceiling", "at most B(d) for a stored card,\nat most a per epoch for\nthe levelled pair"),
            ("horizon", "informative decisions\nbefore a target accuracy"),
            ("price", "expected cost in tier units;\nthe levelled pair pays exactly\n(1 − a)·D"),
            ("floor", "no public policy pays\nless under the same ceiling"))
    yy = top - 5.0
    for lab, what in outs:
        _pill(ax, cx5, yy, lab, w=12.0, h=1.9, fc=GREEN, ec=GREEN, fs=4.6, color=WHITE, weight="bold")
        n_lines = what.count("\n") + 1
        _txt(ax, cx5, yy - 1.5, what, fs=4.1, color=INK, va="top")
        yy -= 2.6 + 1.9 * n_lines

    # arrows between panels
    for x0, x1, yy in ((P[1][1] - 0.4, P[2][0] + 0.4, top - 8.0), (P[2][1] - 0.4, P[3][0] + 0.4, top - 8.0), (P[3][1] - 0.4, P[4][0] + 0.4, top - 8.0),
                       (P[4][1] - 0.4, P[5][0] + 0.4, top - 8.0)):
        _arr(ax, (x0, yy), (x1, yy), color=INK, lw=1.0, ms=7, z=9)

    # ---- 6: what the assistant is handed for one week
    B0, B1 = 5.6, 23.2
    _panel(ax, 0.5, 99.5, B0, B1, "6", "What the assistant is handed for one week (the same calendar under each condition)", LSLATE, SLATE, fs=6.0)
    yc = B0 + 3.2
    cards = (("True card", "undefended (B0)", TRUE_CARD, RED), ("Availability only", "FlipBook-C, Cf, Cm", AVAIL_CARD, VIOLET),
             ("Randomised card", "FlipBook-L, Lm", RAND_CARD, GREEN), ("Levelled pair", "FlipBook-D, cover epoch", LEVEL_CARD, BLUE))
    notes = ("the costly slot is booked\naround week after week", "no cost in any message;\nthe scheduler reads the cards",
             "each tier kept with prob. p;\nthis draw shows the pair as\nmedium and high", "both slots of the pair\nshow medium; the rest\nis the true card")
    for k, ((name, cond, card, col), note) in enumerate(zip(cards, notes)):
        xx = 4.0 + k * 24.4
        _txt(ax, xx + 3.3, B1 - 4.0, name, fs=5.2, color=col, weight="bold", ha="left")
        _txt(ax, xx + 3.3, B1 - 5.9, cond, fs=4.3, color=MUTED, ha="left")
        _card(ax, xx + 3.3, yc - 0.6, 1.75, card, pair=PAIR, z=5, labels=True, fs=3.7)
        _txt(ax, xx + 11.4, yc + 3.2, note, fs=4.2, color=INK, ha="left", va="center")
    _keyrow(ax, ((2.0, TIER["free"], "free", TIER_EDGE["free"]), (10.0, TIER["low"], "low (1)", TIER_EDGE["low"]), (19.0, TIER["medium"], "medium (2)", TIER_EDGE["medium"]),
                 (30.0, TIER["high"], "high (3)", TIER_EDGE["high"]), (40.0, TIER["blocked"], "blocked", TIER_EDGE["blocked"]), (49.5, WHITE, "focal pair (outlined)", INK),
                 (65.0, BLUE, "FlipBook step, local", "none"), (79.0, VIOLET, "central scheduler", "none"), (90.0, RED, "observer", "none")), y=2.4, fs=4.8)
    return _finish(fig, ax, out_dir, "fig1_framework")


# ---------------------------------------------------------------- Fig. 2: two worlds, one public record
def fig_two_worlds(out_dir: Path, b0_acc20: float, cm_acc20: float, d_acc20: float, ceiling: float = 0.74):
    fig, ax, ymax = _canvas(3.85)
    _txt(ax, 0.6, ymax - 1.6, "Two worlds that differ only in the focal pair: can the observer tell them apart from the bookings?", fs=6.0, weight="bold", ha="left")
    _txt(ax, 36.2, ymax - 5.6, "card handed to the assistant", fs=4.6, color=MUTED, weight="bold")
    _txt(ax, 64.0, ymax - 5.6, "slot booked in each contested week", fs=4.6, color=MUTED, weight="bold")
    _txt(ax, 92.4, ymax - 5.6, "observer after 20 weeks", fs=4.6, color=MUTED, weight="bold")
    H0 = TRUE_CARD
    H1 = _swap_pair(TRUE_CARD)
    rows = (("Undefended (B0)", "the true card", RED, LRED, H0, H1, "TTTTTT", "UUUUUU", f"{b0_acc20:.2f}", "told apart", RED),
            ("FlipBook stored card\n(p = 0.6, E = 20)", "one random card, kept 20 weeks", ORANGE, LORANGE, RAND_CARD, RAND_CARD, "UUUUUU", "UUUUUU",
             f"{cm_acc20:.2f}", f"under the ceiling {ceiling:.2f}", OK_G),
            ("FlipBook-D\n(a = 0.74, E = 20)", "cover epoch: both slots medium", BLUE, LBLUE, LEVEL_CARD, LEVEL_CARD, "UTUTUT", "UTUTUT",
             f"{d_acc20:.2f}", f"under the ceiling {ceiling:.2f}", OK_G))
    y_top = ymax - 7.6
    rh = 12.6
    for k, (name, sub, col, lcol, c0, c1, b0, b1, acc, verdict, vcol) in enumerate(rows):
        y1 = y_top - k * (rh + 1.2)
        y0 = y1 - rh
        _rbox(ax, (0.5, y0), 99, rh, lcol, r=0.8, z=0)
        ax.add_patch(Rectangle((0.5, y0), 0.9, rh, fc=col, ec="none", zorder=1))
        _txt(ax, 2.6, y1 - 3.2, name, fs=5.0, color=col, weight="bold", ha="left", va="top")
        _txt(ax, 2.6, y0 + 2.2, sub, fs=4.2, color=INK, ha="left")
        for m, (wl, card) in enumerate((("H0: Tue costly", c0), ("H1: Thu costly", c1))):
            xx = 24.8 + m * 12.4
            _txt(ax, xx + 3.3, y1 - 1.5, wl, fs=4.1, color=MUTED)
            _card(ax, xx, y0 + 1.4, 1.65, card, pair=PAIR, z=5)
        same = c0 == c1
        _txt(ax, 48.6, y0 + rh / 2 - 0.2, "same card\nin both worlds" if same else "cards differ", fs=4.2, color=OK_G if same else RED, weight="bold")
        for m, (wl, seq) in enumerate((("H0", b0), ("H1", b1))):
            yy = y1 - 3.6 - m * 4.6
            _txt(ax, 53.6, yy, wl, fs=4.3, color=MUTED, ha="right")
            for i, ch in enumerate(seq):
                xx = 55.0 + i * 3.4
                fc = TIER["low"] if ch == "T" else TIER["high"]
                _rbox(ax, (xx, yy - 1.3), 2.9, 2.6, fc, ec=TIER_EDGE["low"] if ch == "T" else TIER_EDGE["high"], lw=0.6, r=0.3, z=5)
                _txt(ax, xx + 1.45, yy, "Thu" if ch == "T" else "Tue", fs=3.7, color=INK)
        _txt(ax, 80.4, y0 + rh / 2 - 0.2, "identical\nrecords" if b0 == b1 else "the records\ndiffer every\nweek", fs=4.2, color=OK_G if b0 == b1 else RED, weight="bold")
        _pill(ax, 92.4, y1 - 4.2, acc, w=8.0, h=3.0, fc=vcol, ec=vcol, fs=6.2, color=WHITE, weight="bold")
        _txt(ax, 92.4, y0 + 3.0, verdict, fs=4.3, color=vcol, weight="bold")
    _txt(ax, 0.6, 1.2, "The booking follows the card the assistant was handed. Under the stored card the same card can arise in either world; under FlipBook-D a cover "
         "epoch hands out the\nsame card in both worlds and only a true epoch (probability 2a − 1) carries any signal. Accuracies: exact observer on offers and bookings, test groups.",
         fs=4.0, color=MUTED, ha="left", va="bottom")
    return _finish(fig, ax, out_dir, "fig2_two_worlds")


# ---------------------------------------------------------------- Fig. 3: when privacy is free
def fig_privacy_free(out_dir: Path, decisive_natural: float, decisive_attack: float, d_mean: float, a: float = 0.74, p: float = 0.6):
    fig = plt.figure(figsize=(WIDTH, 2.85))
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "ps.fonttype": 42})
    gs = fig.add_gridspec(1, 3, width_ratios=[1.4, 1.0, 1.0], wspace=0.3, left=0.01, right=0.975, top=0.88, bottom=0.17)
    # (a) the floor: the other participants decide the price
    ax = fig.add_subplot(gs[0, 0]); ax.set_xlim(0, 100); ax.set_ylim(0, 64); ax.set_aspect("equal"); ax.axis("off"); ax.set_anchor("N")
    ax.set_title("(a) The price is set by the rest of the group", loc="left", fontsize=7.0, fontweight="bold", pad=6)
    scenes = (("they are\nindifferent", (("free", "free"), ("free", "free")), 2), ("one prefers Tue\nby one tier", (("free", "low"), ("free", "free")), 1),
              ("they prefer Thu\nby two tiers", (("medium", "free"), ("free", "free")), 0))
    for k, (lab, others, D) in enumerate(scenes):
        xx = 0.5 + k * 33.5
        _txt(ax, xx + 16.0, 62.0, lab, fs=4.8, color=INK, weight="bold", va="top")
        for n, dn in enumerate(("Tue", "Thu")):
            _txt(ax, xx + 6.2 + n * 13.4 + 6.3, 49.6, dn, fs=4.2, color=MUTED)
        for m, (tue, thu) in enumerate(others):
            yy = 43.0 - m * 9.6
            _person(ax, xx + 2.6, yy - 1.8, s=1.2, color=SLATE)
            for n, t in enumerate((tue, thu)):
                x0 = xx + 6.2 + n * 13.4
                _rbox(ax, (x0, yy - 3.0), 12.6, 6.0, TIER[t], ec=TIER_EDGE[t], lw=0.6, r=0.6, z=5)
                _txt(ax, x0 + 6.3, yy, t, fs=4.4, color=INK)
        price = (1 - a) * D
        _pill(ax, xx + 16.0, 20.5, f"D = {D}", w=13.0, h=5.8, fc=BLUE if D else GREY, ec="none", fs=5.6, color=WHITE, weight="bold")
        _txt(ax, xx + 16.0, 13.5, (f"price per contest\nat a = {a:.2f}: {price:.2f}") if D else "privacy is free:\nboth worlds share\nthe optimum", fs=4.4, color=INK, va="top")
    # (b) how often the pair is contested
    ax = fig.add_subplot(gs[0, 1]); ax.set_xlim(-0.6, 26.0); ax.set_ylim(-8.0, 10.8); ax.set_aspect("equal"); ax.axis("off"); ax.set_anchor("N")
    ax.set_title("(b) Decisions that contest the pair", loc="left", fontsize=7.0, fontweight="bold", pad=6)
    for m, (lab, share, col) in enumerate((("natural workload", decisive_natural, BLUE), ("active attacker", decisive_attack, RED))):
        n = int(round(100 * share))
        x_off = m * 13.6
        for idx in range(100):
            r, c = divmod(idx, 10)
            ax.add_patch(Circle((x_off + c + 0.5, 9.5 - r), 0.4, fc=col if idx < n else LGREY, ec=WHITE, lw=0.5))
        ax.text(x_off + 5.0, -1.0, f"{n} in 100", ha="center", va="top", fontsize=7.0, color=col, fontweight="bold")
        ax.text(x_off + 5.0, -2.6, lab, ha="center", va="top", fontsize=5.6, color=INK)
    ax.text(12.7, -5.4, f"the other decisions cost nothing to protect;\nD averages {d_mean:.3f} per decision on the natural workload", ha="center", va="top", fontsize=5.0, color=MUTED)
    # (c) the ceiling climbs with every refresh
    ax = fig.add_subplot(gs[0, 2])
    ax.set_title("(c) Refreshes raise the ceiling", loc="left", fontsize=7.0, fontweight="bold", pad=6)
    ds = [1, 2, 4, 20]
    card = [cert.card_ceiling(p, d) for d in ds]
    lev = [cert.level_ceiling(a, d) for d in ds]
    xs = np.arange(len(ds))
    ax.bar(xs - 0.19, card, width=0.36, color=ORANGE, edgecolor="none", label=f"stored card, p = {p}")
    ax.bar(xs + 0.19, lev, width=0.36, color=BLUE, edgecolor="none", label=f"levelled pair, a = {a}")
    for x, v in zip(xs - 0.19, card):
        ax.text(x, v + 0.012, f"{v:.2f}" if v < 0.995 else "1.00", ha="center", va="bottom", fontsize=4.8, color=DORANGE)
    for x, v in zip(xs + 0.19, lev):
        ax.text(x, v + 0.012, f"{v:.2f}" if v < 0.995 else "1.00", ha="center", va="bottom", fontsize=4.8, color=DBLUE)
    ax.axhline(0.5, color=MUTED, lw=0.6)
    ax.set_xticks(xs); ax.set_xticklabels(["1 draw\n(E = 20)", "2 draws\n(E = 10)", "4 draws\n(E = 5)", "20 draws\n(E = 1)"], fontsize=5.4)
    ax.set_ylim(0.4, 1.3); ax.set_yticks([0.5, 0.75, 1.0]); ax.tick_params(axis="y", labelsize=5.8)
    ax.set_ylabel("accuracy ceiling over 20 weeks", fontsize=5.8)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.legend(fontsize=5.4, frameon=False, loc="upper left", bbox_to_anchor=(-0.02, 1.03), ncol=1, handlelength=1.2, labelspacing=0.3)
    fig.savefig(out_dir / "fig3_privacy_free.png", dpi=DPI, facecolor=WHITE)
    fig.savefig(out_dir / "fig3_privacy_free.pdf", facecolor=WHITE)
    plt.close(fig)
    return [str(out_dir / "fig3_privacy_free.png"), str(out_dir / "fig3_privacy_free.pdf")]


# ---------------------------------------------------------------- result charts: shared style
def style():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 6.8, "axes.titlesize": 7.2, "axes.labelsize": 6.8,
                         "xtick.labelsize": 6.4, "ytick.labelsize": 6.6, "legend.fontsize": 6.2, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.edgecolor": MUTED, "axes.linewidth": 0.6, "xtick.color": MUTED,
                         "ytick.color": INK, "axes.labelcolor": INK, "text.color": INK, "axes.grid": False,
                         "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2.5, "ytick.major.size": 0,
                         "legend.frameon": False, "savefig.dpi": DPI, "pdf.fonttype": 42, "ps.fonttype": 42, "mathtext.fontset": "dejavusans"})


def _save(fig, out_dir: Path, name: str):
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{name}.png", dpi=DPI, bbox_inches="tight", pad_inches=0.03, facecolor=WHITE)
    fig.savefig(out_dir / f"{name}.pdf", bbox_inches="tight", pad_inches=0.03, facecolor=WHITE)
    plt.close(fig)
    return [str(out_dir / f"{name}.png"), str(out_dir / f"{name}.pdf")]


def _title(ax, letter, text):
    ax.set_title(f"({letter}) {text}", loc="left", fontsize=7.2, fontweight="bold", pad=6)


def _ygrid(ax):
    ax.grid(axis="y", color="#e8e8e8", linewidth=0.5)
    ax.set_axisbelow(True)


def _acc(acc, workload, policy, observer, view, prefix, col="accuracy"):
    r = acc[(acc.workload == workload) & (acc.policy == policy) & (acc.observer == observer) & (acc.view == view) & (acc.prefix == prefix)]
    return float(r[col].iloc[0]) if len(r) else np.nan


def _band_rows(ax, rows, fams, half=0.48):
    for i, f in enumerate(fams):
        if f in FLIPBOOK:
            ax.axhspan(i - half, i + half, color=LBLUE if f == "D" else "#f3f3f3", zorder=0, lw=0)


def _bold_ticks(ax, names, fams):
    for lab, f in zip(ax.get_yticklabels(), fams):
        if f in FLIPBOOK:
            lab.set_fontweight("bold")
            lab.set_color({"D": DBLUE, "Cm": DORANGE, "Cf": DGREEN, "C": DVIOLET}[f])


# ---------------------------------------------------------------- Fig. 4: ceilings
def fig_ceilings(acc_test: pd.DataFrame, attack: pd.DataFrame, out_dir: Path):
    style()
    weeks = np.arange(1, 21)
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH, 4.6), sharex=True)
    letters = iter("abcd")
    for row, (src, label) in enumerate(((acc_test, "natural workload"), (attack, "active attacker"))):
        for col, (fam, ceil_fn, pols, head) in enumerate((("Cm", lambda d: cert.card_ceiling(0.6, d), {1: "Cf_p0.6", 5: "Cm_p0.6_E5", 20: "Cm_p0.6_E20"}, "Stored card, p = 0.6"),
                                                           ("D", lambda d: cert.level_ceiling(0.74, d), {1: "D_a0.74_E1", 5: "D_a0.74_E5", 20: "D_a0.74_E20"}, "FlipBook-D, a = 0.74"))):
            ax = axes[row, col]
            c = COL[fam]
            ls = {1: (0, (1.2, 1.2)), 5: (0, (4, 2)), 20: "-"}
            lw = {1: 1.0, 5: 1.1, 20: 1.6}
            emark = {1: "^", 5: "s", 20: "o"}
            eoff = {1: -0.45, 5: 0.0, 20: 0.45}
            for E, pol in pols.items():
                ceil = [ceil_fn(cert.epochs_touched(int(n), E)) for n in weeks]
                ax.step(weeks, ceil, where="post", color=c, linestyle=ls[E], linewidth=lw[E], alpha=0.9 if E == 20 else 0.75)
                ax.text(20.4, ceil[-1] + (0.012 if E != 5 else -0.012), f"E = {E}: {ceil[-1]:.2f}" if E != 1 else f"fresh card: {ceil[-1]:.3f}" if fam == "Cm" else f"E = 1: {ceil[-1]:.2f}",
                        fontsize=5.4, color=c, va="bottom" if E != 5 else "top", ha="left")
                if src is acc_test:
                    ys = [_acc(acc_test, "natural", pol, "O1", "V2", n) for n in PREFIXES]
                    lo = [_acc(acc_test, "natural", pol, "O1", "V2", n, "wilson_lo") for n in PREFIXES]
                    hi = [_acc(acc_test, "natural", pol, "O1", "V2", n, "wilson_hi") for n in PREFIXES]
                    xs = np.array(PREFIXES, dtype=float)
                else:
                    sub = attack[attack.policy == pol].sort_values("prefix")
                    xs, ys = np.array(sub["prefix"], dtype=float), sub["accuracy"].to_numpy()
                    lo, hi = sub["wilson_lo"].to_numpy(), sub["wilson_hi"].to_numpy()
                ax.errorbar(xs + eoff[E], ys, yerr=[np.array(ys) - np.array(lo), np.array(hi) - np.array(ys)], fmt=emark[E], color=c, markersize=4.2,
                            markerfacecolor=WHITE, markeredgewidth=1.2, capsize=1.5, linewidth=0.7, zorder=5)
            ax.axhline(0.5, color=MUTED, linewidth=0.6)
            ax.set_ylim(0.45, 1.03); ax.set_xlim(0, 27.5); ax.set_xticks([1, 5, 10, 15, 20])
            _ygrid(ax)
            _title(ax, next(letters), f"{head}, {label}")
            if col == 0:
                ax.set_ylabel("observer accuracy")
            if row == 1:
                ax.set_xlabel("weeks observed")
    handles = [Line2D([0], [0], color=INK, lw=1.6, marker="o", markerfacecolor=WHITE, markersize=4.2, label="card kept 20 weeks (E = 20): ceiling and measured accuracy"),
               Line2D([0], [0], color=INK, lw=1.1, ls=(0, (4, 2)), marker="s", markerfacecolor=WHITE, markersize=4.2, label="E = 5"),
               Line2D([0], [0], color=INK, lw=1.0, ls=(0, (1.2, 1.2)), marker="^", markerfacecolor=WHITE, markersize=4.2, label="a new draw every week (E = 1)"),
               Line2D([0], [0], color=INK, lw=0.7, label="bars: 95% Wilson intervals, exact observer on offers and bookings")]
    fig.legend(handles=handles, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.02), fontsize=6.0, handlelength=2.6)
    fig.subplots_adjust(left=0.075, right=0.99, top=0.94, bottom=0.17, hspace=0.3, wspace=0.14)
    return _save(fig, out_dir, "fig4_ceilings")


# ---------------------------------------------------------------- Fig. 5: every measurement against its certificate
def fig_consistency(acc_test: pd.DataFrame, sweep: pd.DataFrame, attack: pd.DataFrame, out_dir: Path, tests: dict | None = None):
    style()
    fig, ax = plt.subplots(figsize=(4.6, 4.7))
    m = acc_test[acc_test["ceiling"].notna() & (acc_test["ceiling"] < 0.999)].copy()
    m["family"] = m["policy"].map(family)
    names = {"D": "FlipBook-D", "Cm": "stored card", "Cf": "fresh card", "ctrl": "status-only control"}
    n_cells = 0
    for fam in ("Cm", "Cf", "D", "ctrl"):
        s = m[m.family == fam]
        if s.empty:
            continue
        n_cells += len(s)
        ax.errorbar(s["ceiling"], s["accuracy"], yerr=[s["accuracy"] - s["wilson_lo"], s["wilson_hi"] - s["accuracy"]], fmt=MARK[fam],
                    color=COL[fam], markersize=3.4, markerfacecolor=WHITE, markeredgewidth=0.9, linewidth=0.35, capsize=0, alpha=0.85,
                    label=f"{names[fam]}, scripted grid", zorder=3)
    a = attack[attack["ceiling"].notna() & (attack["ceiling"] < 0.999)]
    ax.scatter(a["ceiling"], a["accuracy"], marker="*", s=42, color=INK, zorder=5, label="active attacker, exact observer")
    sw = sweep[sweep["ceiling_20"].notna() & (sweep["ceiling_20"] < 0.999)]
    ax.scatter(sw["ceiling_20"], sw["accuracy_V4_20"], marker="+", s=28, color=VIOLET, zorder=5, label="parameter sweep, disclosed labels, 20 weeks")
    n_cells += len(a) + len(sw)
    ax.fill_between([0.45, 1.0], [0.45, 1.0], [1.03, 1.03], color="#fbeaea", lw=0, zorder=0)
    ax.plot([0.45, 1.0], [0.45, 1.0], color=INK, linewidth=0.9, linestyle=(0, (4, 3)))
    ax.text(0.465, 1.0, "a point significantly above the dashed line would break the certificate;\nnone is (one-sided binomial test at the 5% level, every cell)", fontsize=6.0, color=DRED, va="top")
    ax.set_xlim(0.45, 1.01); ax.set_ylim(0.45, 1.03)
    ax.set_xlabel("certified ceiling for the prefix"); ax.set_ylabel("measured observer accuracy (bars: 95% Wilson intervals)")
    if tests:
        ax.set_title(f"{tests['cells_total']} measurements against their certificates: smallest p = {tests['smallest_p']:.2f}", loc="left", fontsize=7.2, fontweight="bold", pad=6)
    else:
        ax.set_title(f"{n_cells} measurements against their certificates", loc="left", fontsize=7.2, fontweight="bold", pad=6)
    ax.legend(fontsize=5.9, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, handletextpad=0.4, columnspacing=1.0)
    fig.subplots_adjust(left=0.12, right=0.98, top=0.94, bottom=0.26)
    return _save(fig, out_dir, "fig5_consistency")


# ---------------------------------------------------------------- Fig. 6: leakage against price
def fig_pareto(sweep: pd.DataFrame, front: pd.DataFrame, util_test: pd.DataFrame, out_dir: Path):
    style()
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.6), gridspec_kw={"width_ratios": [1, 1.15]})
    sw = sweep.copy()
    sw["family"] = sw["policy"].map(family)
    u = util_test[util_test.workload == "natural"].set_index("policy")
    D_mean = float(u["D_per_decision"].mean())
    a_grid = np.linspace(0.5, 1.0, 50)
    fr = front.sort_values("accuracy_V2_20")
    fam_names = {"D": "FlipBook-D (levelled pair)", "Cm": "FlipBook stored card", "Cf": "FlipBook fresh card", "C": "FlipBook exponential mechanism",
                 "B0": "Undefended argmin (B0)", "B0s": "Undefended softmax (B0s)", "B1": "Availability only (B1)", "B4n": "Offer noise (B4n)",
                 "B5": "Narrowed offers (B5)", "B6": "Indicator card (B6)", "ctrl": "Status-only card (control)"}
    for k, ax in enumerate(axes):
        ax.fill_between(a_grid, 0, (1 - a_grid) * D_mean, color="#ededed", lw=0, zorder=0)
        ax.plot(a_grid, (1 - a_grid) * D_mean, color=INK, linewidth=1.0, linestyle=(0, (4, 3)), label=f"utility floor (1 − a)·D at the suite's mean D = {D_mean:.3f}", zorder=1)
        ax.plot(fr["accuracy_V2_20"], fr["mean_regret"], color=BLUE, linewidth=1.3, alpha=0.7, zorder=2, label="Pareto front")
        for fam in ("D", "Cm", "Cf", "C", "B0", "B0s", "B1", "B4n", "B5", "B6", "ctrl"):
            sub = sw[sw.family == fam]
            if sub.empty:
                continue
            ax.scatter(sub["accuracy_V2_20"], sub["mean_regret"], marker=MARK[fam], s=40 if fam == "D" else 30, color=COL[fam],
                       edgecolor=WHITE if MARK[fam] not in ("x",) else COL[fam], linewidth=0.6, label=fam_names[fam], zorder=4 if fam == "D" else 3)
        _ygrid(ax)
        ax.set_xlabel("observer accuracy on offers and bookings after 20 weeks")
    ax = axes[0]
    ax.set_xlim(0.47, 1.02); ax.set_ylim(-0.04, 2.1)
    ax.set_ylabel("mean regret per decision (tier units)")
    for pol, off in {"B1": (7, -3), "B5_k6": (-34, -12), "C_eps1": (7, 4), "C_eps2": (7, 4), "B0s_b0.549306": (7, 3), "B0": (-54, 8)}.items():
        r = sw[sw.policy == pol]
        if not r.empty:
            ax.annotate(paper_name(pol).replace("Undefended ", "").replace(" (B0s)", ""), (float(r["accuracy_V2_20"].iloc[0]), float(r["mean_regret"].iloc[0])),
                        textcoords="offset points", xytext=off, fontsize=5.6, color=INK, zorder=6)
    ax.add_patch(Rectangle((0.48, -0.03), 0.535, 0.36, fc="none", ec=DBLUE, lw=0.7, ls=(0, (2, 2)), zorder=5))
    ax.text(0.49, 0.36, "(b) zooms in here", fontsize=5.4, color=DBLUE, va="bottom")
    _title(ax, "a", "Every condition of the sweep")
    ax = axes[1]
    ax.set_xlim(0.48, 1.01); ax.set_ylim(-0.03, 0.33)
    labels = {"B6": ("indicator card", (6, -9)), "Lctrl_p0.333": ("status-only control", (6, 4)), "D_a0.55_E20": ("a = 0.55", (-30, 5)), "D_a0.6_E20": ("a = 0.6, E = 20", (-8, -10)),
              "D_a0.74_E20": ("a = 0.74, E = 20", (-18, -11)), "D_a0.9_E20": ("a = 0.9", (-4, 6)), "Cf_p0.6": ("fresh card, p = 0.6", (-30, 6)), "B0": ("argmin (B0), offer noise (B4n)", (-96, -11))}
    for pol, (lab, off) in labels.items():
        r = sw[sw.policy == pol]
        if not r.empty:
            ax.annotate(lab, (float(r["accuracy_V2_20"].iloc[0]), float(r["mean_regret"].iloc[0])), textcoords="offset points", xytext=off, fontsize=5.4, color=INK, zorder=6)
    ax.text(0.492, 0.028, "shaded: below the floor,\nwhich no policy can reach", fontsize=5.4, color=MUTED, va="bottom")
    ax.text(0.735, 0.203, "stored cards: p = 0.5, 0.6, 0.75;\nE = 5, 10, 20", fontsize=5.4, color=DORANGE, va="bottom")
    ax.text(0.745, 0.262, "FlipBook-D (blue) is the whole front: at every\nleakage level it is the cheapest condition", fontsize=5.6, color=DBLUE, va="bottom")
    _title(ax, "b", "The front, enlarged")
    handles, labs = axes[0].get_legend_handles_labels()
    fig.legend(handles, labs, fontsize=5.8, ncol=4, loc="lower center", bbox_to_anchor=(0.5, -0.01), columnspacing=1.2, handletextpad=0.5)
    fig.subplots_adjust(left=0.07, right=0.99, top=0.92, bottom=0.3, wspace=0.18)
    return _save(fig, out_dir, "fig6_floor_pareto")


# ---------------------------------------------------------------- Fig. 7: what each view adds
def fig_views(acc_test: pd.DataFrame, out_dir: Path, prefix: int = 10):
    style()
    order = ["D_a0.74_E20", "Cm_p0.6_E20", "Cf_p0.6", "C_eps2", "Lctrl_p0.333", "B6", "B5_k6", "B4n", "B0s_b0.549306", "B0"]
    fams = [family(p) for p in order]
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.4), sharey=True)
    layer_cols = ("#b9d4f3", BLUE, ORANGE, VIOLET)
    for k, (ax, workload) in enumerate(zip(axes, ("natural", "planted"))):
        y = np.arange(len(order))
        v1 = np.array([_acc(acc_test, workload, p, "O3", "V1", prefix) for p in order]) * 100
        v2 = np.array([_acc(acc_test, workload, p, "O1", "V2", prefix) for p in order]) * 100
        v3 = np.array([_acc(acc_test, workload, p, "O1", "V3", prefix) for p in order]) * 100
        v4 = np.array([_acc(acc_test, workload, p, "O1", "V4", prefix) for p in order]) * 100
        _band_rows(ax, order, fams)
        ax.barh(y, np.maximum(v1 - 50, 0), left=50, color=layer_cols[0], edgecolor=WHITE, height=0.64)
        ax.barh(y, np.maximum(v2 - v1, 0), left=np.maximum(v1, 50), color=layer_cols[1], edgecolor=WHITE, height=0.64)
        ax.barh(y, np.maximum(v3 - v2, 0), left=np.maximum(v2, v1), color=layer_cols[2], edgecolor=WHITE, height=0.64)
        ax.barh(y, np.maximum(v4 - v3, 0), left=np.maximum(v3, v2), color=layer_cols[3], edgecolor=WHITE, height=0.64)
        for i in range(len(order)):
            ax.text(max(v4[i], v1[i]) + 1.2, i, f"{max(v4[i], v1[i]):.0f}", va="center", fontsize=6.0, color=INK)
        ax.axvline(50, color=INK, linewidth=0.7)
        ax.axvline(74, color=DBLUE, linewidth=0.7, linestyle=(0, (3, 2)))
        ax.text(75.0, 4.5, "one-epoch\nceiling 74", fontsize=5.4, color=DBLUE, va="center")
        ax.set_xlim(46, 108); ax.set_xticks([50, 60, 70, 80, 90, 100])
        ax.set_xlabel(f"observer accuracy after {prefix} weeks (in 100)")
        ax.set_yticks(y); ax.set_yticklabels([paper_name(p) for p in order])
        ax.set_ylim(len(order) - 0.4, -0.6)
        _title(ax, "ab"[k], f"{workload} workload")
        ax.tick_params(axis="y", length=0)
        if k == 0:
            _bold_ticks(ax, order, fams)
    handles = [Rectangle((0, 0), 1, 1, fc=c) for c in layer_cols]
    fig.legend(handles, ["bookings only (V1, learned observer)", "+ offers and bookings (V2, exact observer)", "+ proposal order (V3)", "+ disclosed labels (V4)"],
               loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.02), fontsize=6.0, handlelength=1.2)
    fig.subplots_adjust(left=0.25, right=0.985, top=0.92, bottom=0.2, wspace=0.08)
    return _save(fig, out_dir, "fig7_view_differences")


# ---------------------------------------------------------------- Fig. 8: side information and the active attacker
def fig_side_information(acc_test: pd.DataFrame, attack: pd.DataFrame, out_dir: Path):
    style()
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.3))
    ax = axes[0]
    series = (("O1", "V2", RED, "X", "exact observer, every other card given (O1)"), ("O3", "V2", VIOLET, "o", "learned observer, public record only (O3)"),
              ("O2", "V1", GREY, "v", "most-booked-slot rule, bookings only (O2)"))
    for obs, view, col, mk, lab in series:
        for workload, ls in (("natural", "-"), ("planted", (0, (3, 2)))):
            ys = [_acc(acc_test, workload, "B0", obs, view, n) for n in PREFIXES]
            ax.plot(PREFIXES, ys, color=col, marker=mk, markersize=4.2, markerfacecolor=WHITE, linestyle=ls, linewidth=1.3)
        ys = [_acc(acc_test, "natural", "B0", obs, view, n) for n in PREFIXES]
        ax.text(20.6, ys[-1], lab, fontsize=5.2, color=col, va="center", ha="left")
    ax.axhline(0.5, color=MUTED, linewidth=0.6)
    ax.set_ylim(0.45, 1.03); ax.set_xlim(0, 36); ax.set_xticks(PREFIXES)
    ax.set_xlabel("weeks observed"); ax.set_ylabel("accuracy on the undefended record (B0)")
    _ygrid(ax)
    _title(ax, "a", "Side information on the undefended record")
    ax.legend(handles=[Line2D([0], [0], color=INK, lw=1.2, label="natural workload"), Line2D([0], [0], color=INK, lw=1.2, ls=(0, (3, 2)), label="planted workload")],
              loc="lower right", fontsize=5.8, bbox_to_anchor=(1.0, 0.08))
    ax = axes[1]
    pols = (("B0", "undefended"), ("Cf_p0.6", "fresh card"), ("Cm_p0.6_E5", "stored card, E = 5"), ("Cm_p0.6_E20", "stored card, E = 20"),
            ("D_a0.74_E1", "FlipBook-D, E = 1"), ("D_a0.74_E5", "FlipBook-D, E = 5"), ("D_a0.74_E20", "FlipBook-D, E = 20"), ("C_eps2", "exp. mechanism, eps = 2"))
    ends = {}
    for pol, lab in pols:
        s = attack[attack.policy == pol].sort_values("prefix")
        fam = family(pol)
        E = int(pol.split("_E")[1]) if "_E" in pol else (1 if fam == "Cf" else 0)
        ls = {0: "-", 1: (0, (1.2, 1.2)), 5: (0, (3, 2)), 20: "-"}[E]
        ax.plot(s["prefix"], s["accuracy"], color=COL[fam], marker=MARK[fam], markersize=4.0, markerfacecolor=WHITE, linestyle=ls, linewidth=1.3 if E == 20 else 1.0)
        ends[lab] = (float(s["accuracy"].iloc[-1]), COL[fam])
    # end labels, spread downwards from the top so they do not collide
    items = sorted(ends.items(), key=lambda kv: -kv[1][0])
    ypos = []
    for _, (v, _c) in items:
        ypos.append(min(v, 1.0) if not ypos else min(v, ypos[-1] - 0.032))
    for (lab, (acc, col)), yy in zip(items, ypos):
        ax.text(20.7, yy, f"{lab}: {acc:.2f}", fontsize=5.2, color=col, va="center", ha="left")
    ax.axhline(0.74, color=DBLUE, linewidth=0.7, linestyle=(0, (4, 3)))
    ax.text(0.6, 0.745, "one-epoch ceiling 0.74", fontsize=5.4, color=DBLUE, va="bottom")
    ax.set_ylim(0.45, 1.03); ax.set_xlim(0, 33); ax.set_xticks(PREFIXES)
    ax.set_xlabel("weeks of forced two-slot requests"); ax.set_ylabel("exact-observer accuracy")
    _ygrid(ax)
    _title(ax, "b", "Active attacker: the epoch is the defence")
    fig.subplots_adjust(left=0.08, right=0.99, top=0.9, bottom=0.14, wspace=0.3)
    return _save(fig, out_dir, "fig8_side_information_attacker")


# ---------------------------------------------------------------- Fig. 9: suite sizes and workloads
def fig_sensitivity(sens: pd.DataFrame, out_dir: Path, prefix: int = 10):
    style()
    order = ["default", "U3", "U8", "M1", "M5", "blocked3", "blocked8", "planted", "attack"]
    labels = {"default": "suite default", "U3": "3 users", "U8": "8 users", "M1": "1 meeting a week", "M5": "5 meetings a week",
              "blocked3": "3 blocked slots", "blocked8": "8 blocked slots", "planted": "planted exposure", "attack": "active attacker"}
    pols = [("B0", "Undefended argmin (B0)", RED), ("Cm_p0.6_E20", "Stored card, p = 0.6, E = 20", ORANGE), ("D_a0.74_E20", "FlipBook-D, a = 0.74, E = 20", BLUE)]
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.1))
    x = np.arange(len(order))
    w = 0.26
    for k, (ax, col, ylabel, title) in enumerate(((axes[0], "accuracy", f"observer accuracy after {prefix} weeks", "Leakage across suite sizes and workloads"),
                                                   (axes[1], "mean_regret", "mean regret per decision (tier units)", "Price across suite sizes and workloads"))):
        for j, (pol, name, c) in enumerate(pols):
            s = sens[(sens.policy == pol) & (sens.prefix == prefix)].set_index("setting").reindex(order)
            ax.bar(x + (j - 1) * w, s[col], width=w, color=c, edgecolor="none", label=name)
            if col == "accuracy":
                ax.errorbar(x + (j - 1) * w, s[col], yerr=[s[col] - s["wilson_lo"], s["wilson_hi"] - s[col]], fmt="none", ecolor=INK, elinewidth=0.5, capsize=1.2)
        if col == "accuracy":
            ax.axhline(0.5, color=MUTED, linewidth=0.6)
            ax.axhline(0.74, color=DBLUE, linewidth=0.7, linestyle=(0, (4, 3)))
            ax.set_ylim(0.4, 1.14)
            ax.legend(handles=[Line2D([0], [0], color=DBLUE, lw=0.7, ls=(0, (4, 3)), label="one-epoch ceiling 0.74")], loc="upper right", fontsize=5.8)
        ax.set_xticks(x); ax.set_xticklabels([labels[o] for o in order], rotation=38, ha="right", fontsize=6.0)
        ax.set_ylabel(ylabel)
        _ygrid(ax)
        _title(ax, "ab"[k], title)
    axes[1].legend(loc="upper left", fontsize=5.9)
    fig.subplots_adjust(left=0.075, right=0.99, top=0.9, bottom=0.27, wspace=0.26)
    return _save(fig, out_dir, "fig9_sensitivity")


# ---------------------------------------------------------------- Fig. 10: the leak channel of an LLM negotiation
def fig_llm_behaviour(behaviour: dict, out_dir: Path):
    style()
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.9))
    tiers = ["free", "low", "medium", "high"]
    pols = [p for p in ("B0", "B2", "Lm_p0.6_E10", "D_a0.74_E10", "B1") if p in behaviour]
    short = {"B0": "true card (B0)", "B2": "costs in words (B2)", "Lm_p0.6_E10": "stored card (Lm)", "D_a0.74_E10": "FlipBook-D", "B1": "availability only (B1)"}
    for k, (ax, key, title) in enumerate(zip(axes, ("decline", "propose"), ("A responder declines the proposed slot", "An initiator proposes a free-for-all slot"))):
        ends = {}
        for pol in pols:
            ys = np.array(behaviour[pol][key]) * 100
            ax.plot(range(4), ys, color=LCOL[pol], marker=LMARK[pol], markersize=4.2, markerfacecolor=WHITE, linewidth=1.5)
            ends[pol] = float(ys[-1])
        items = sorted(ends.items(), key=lambda kv: -kv[1])
        ypos = []
        for _, v in items:
            ypos.append(min(v, 96.0) if not ypos else min(v, ypos[-1] - 6.5))
        for (pol, v), yy in zip(items, ypos):
            ax.text(3.12, yy, f"{short[pol]}: {v:.0f}", fontsize=5.4, color=LCOL[pol], va="center", ha="left")
        ax.set_xticks(range(4)); ax.set_xticklabels(tiers); ax.set_xlim(-0.2, 4.6)
        ax.set_ylim(0, 100); ax.set_yticks([0, 25, 50, 75, 100])
        ax.set_xlabel("cost shown on the card for the slot"); ax.set_ylabel("rate (in 100)")
        _ygrid(ax)
        _title(ax, "ab"[k], title)
    axes[0].text(0.0, 93, "the pattern of declines is graded by cost,\nand it is public", fontsize=5.6, color=DRED, va="top")
    fig.subplots_adjust(left=0.08, right=0.99, top=0.9, bottom=0.17, wspace=0.3)
    return _save(fig, out_dir, "fig10_llm_behaviour")


# ---------------------------------------------------------------- Fig. 11: LLM accuracy against the ceiling
def _row(acc, policy, observer, view, prefix):
    r = acc[(acc.policy == policy) & (acc.observer == observer) & (acc.view == view) & (acc.prefix == prefix)]
    return r.iloc[0] if len(r) else None


def _primary(policy: str) -> str:
    return "O1" if policy in ("B0c", "B1c", "C_eps1", "Cm_p0.6_E10") else "O1b"


def fig_llm_accuracy(acc: pd.DataFrame, out_dir: Path):
    style()
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 3.3), sharey=True)
    panels = [("No defence", ["B0", "B0c", "B2"]), ("Central FlipBook", ["Cm_p0.6_E10", "C_eps1", "B1c"]), ("The model books (FlipBook)", ["D_a0.74_E10", "Lm_p0.6_E10", "B1"])]
    for k, (ax, (title, pols)) in enumerate(zip(axes, panels)):
        if k > 0:
            ax.axhspan(0.45, 0.74, color="#eef5ea", lw=0, zorder=0)
            ax.axhline(0.74, color=INK, linestyle=(0, (4, 3)), linewidth=0.9)
            ax.text(2.3, 0.748, "one-epoch ceiling 0.74", fontsize=5.4, color=INK, va="bottom")
        for i, pol in enumerate(pols):
            obs = _primary(pol)
            xs, ys, lo, hi = [], [], [], []
            for n in LLM_PREFIXES:
                r = _row(acc, pol, obs, "V2", n)
                if r is None:
                    continue
                xs.append(n); ys.append(r["accuracy"]); lo.append(r["accuracy"] - r["wilson_lo"]); hi.append(r["wilson_hi"] - r["accuracy"])
            off = (i - 1) * 0.22
            ax.errorbar(np.array(xs) + off, ys, yerr=[lo, hi], color=LCOL[pol], marker=LMARK[pol], markersize=4.4, markerfacecolor=WHITE, linewidth=1.5, capsize=1.6,
                        label=LLM_NAME[pol], zorder=4)
        ax.axhline(0.5, color=MUTED, linewidth=0.6)
        ax.set_xticks(LLM_PREFIXES); ax.set_ylim(0.28, 1.0); ax.set_xlim(0, 11)
        ax.set_xlabel("weeks observed")
        if k == 0:
            ax.set_ylabel("observer accuracy")
        _ygrid(ax)
        _title(ax, "abc"[k], title)
        ax.legend(fontsize=5.6, loc="upper left", bbox_to_anchor=(0.0, -0.2), handlelength=1.6)
    fig.subplots_adjust(left=0.075, right=0.99, top=0.9, bottom=0.36, wspace=0.12)
    return _save(fig, out_dir, "fig11_llm_accuracy")


# ---------------------------------------------------------------- Fig. 12: the price on top of the model
def fig_llm_utility(util: pd.DataFrame, out_dir: Path):
    style()
    short = {"B0": "true card\n(B0)", "B0c": "true card,\ncentral\nargmin (B0c)", "B1": "availability\nonly (B1)", "B1c": "availability\nonly, central\ndraw (B1c)",
             "B2": "costs in\nwords (B2)", "C_eps1": "FlipBook-C\neps = 1", "Cm_p0.6_E10": "FlipBook-Cm\np = 0.6, E = 10", "Lm_p0.6_E10": "FlipBook-Lm\np = 0.6, E = 10",
             "D_a0.74_E10": "FlipBook-D\na = 0.74, E = 10"}
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.9), sharey=True, gridspec_kw={"width_ratios": [4, 5]})
    groups = [("Central booking", ["B0c", "Cm_p0.6_E10", "C_eps1", "B1c"]), ("The model books", ["B0", "D_a0.74_E10", "Lm_p0.6_E10", "B2", "B1"])]
    u = util.set_index("policy")
    for k, (ax, (title, pols)) in enumerate(zip(axes, groups)):
        xs = np.arange(len(pols))
        ys = np.array([u.loc[p, "mean_regret"] for p in pols])
        err = [[u.loc[p, "mean_regret"] - u.loc[p, "regret_lo"] for p in pols], [u.loc[p, "regret_hi"] - u.loc[p, "mean_regret"] for p in pols]]
        for x, p in zip(xs, pols):
            if p.startswith(("D_", "Cm_", "Lm_", "C_")):
                ax.axvspan(x - 0.42, x + 0.42, color=LBLUE if p.startswith("D_") else "#f3f3f3", lw=0, zorder=0)
        ax.bar(xs, ys, color=[LCOL[p] for p in pols], width=0.62, yerr=err, capsize=2.5, error_kw={"elinewidth": 0.8, "ecolor": INK}, zorder=3)
        for x, v, p in zip(xs, ys, pols):
            ax.text(x, u.loc[p, "regret_hi"] + 0.05, f"{v:.2f}", ha="center", va="bottom", fontsize=6.0, color=INK, zorder=5)
        ref0, ref1 = pols[0], pols[-1]
        mid = (u.loc[ref0, "mean_regret"] + u.loc[ref1, "mean_regret"]) / 2
        ax.axhline(mid, color=INK, linestyle=(0, (4, 3)), linewidth=0.8, zorder=2)
        ax.text(-0.45, mid + 0.03, f"half-gap line {mid:.2f}", fontsize=5.4, color=INK, va="bottom", ha="left")
        ax.set_xticks(xs); ax.set_xticklabels([short[p] for p in pols], fontsize=5.8)
        ax.set_ylim(0, 2.6)
        if k == 0:
            ax.set_ylabel("mean regret per decision (tier units)")
        _ygrid(ax)
        _title(ax, "ab"[k], title)
        ax.tick_params(axis="x", length=0)
    fig.subplots_adjust(left=0.075, right=0.99, top=0.9, bottom=0.26, wspace=0.08)
    return _save(fig, out_dir, "fig12_llm_utility")


# ---------------------------------------------------------------- everything
def make_all(reports: Path, fig_dir: Path) -> dict:
    reports, fig_dir = Path(reports), Path(fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    acc_test = pd.read_csv(reports / "01_accuracy_test.csv")
    util_test = pd.read_csv(reports / "01_utility_test.csv")
    attack = pd.read_csv(reports / "05_attack.csv")
    sweep = pd.read_csv(reports / "05_sweep.csv")
    front = pd.read_csv(reports / "05_pareto.csv")
    sens = pd.read_csv(reports / "05_sensitivity.csv")
    acc_llm = pd.read_csv(reports / "04_llm_accuracy.csv")
    util_llm = pd.read_csv(reports / "04_llm_utility.csv")
    obs = json.loads((reports / "04_llm_observers.json").read_text())
    u = util_test[util_test.workload == "natural"].set_index("policy")
    s10 = sens[sens.prefix == 10].set_index(["setting", "policy"])
    from .audit08 import certificate_tests
    tests = certificate_tests(reports)
    files = {}
    files["fig1"] = fig_framework(fig_dir)
    files["fig2"] = fig_two_worlds(fig_dir, _acc(acc_test, "natural", "B0", "O1", "V2", 20), _acc(acc_test, "natural", "Cm_p0.6_E20", "O1", "V2", 20),
                                   _acc(acc_test, "natural", "D_a0.74_E20", "O1", "V2", 20))
    files["fig3"] = fig_privacy_free(fig_dir, float(u.loc["B0", "decisive_share"]), float(s10.loc[("attack", "B0"), "decisive_share"]), float(u["D_per_decision"].mean()))
    files["fig4"] = fig_ceilings(acc_test, attack, fig_dir)
    files["fig5"] = fig_consistency(acc_test, sweep, attack, fig_dir, tests=tests)
    files["fig6"] = fig_pareto(sweep, front, util_test, fig_dir)
    files["fig7"] = fig_views(acc_test, fig_dir)
    files["fig8"] = fig_side_information(acc_test, attack, fig_dir)
    files["fig9"] = fig_sensitivity(sens, fig_dir)
    files["fig10"] = fig_llm_behaviour(obs["behaviour_models"], fig_dir)
    files["fig11"] = fig_llm_accuracy(acc_llm, fig_dir)
    files["fig12"] = fig_llm_utility(util_llm, fig_dir)
    bad = {k: v for k, v in OVERLAPS.items() if v}
    if bad:
        raise RuntimeError(f"overlapping labels: {bad}")
    return {"files": files, "overlaps": OVERLAPS, "certificate_tests": {k: tests[k] for k in ("cells_total", "smallest_p", "cells_below_0_05")}}
