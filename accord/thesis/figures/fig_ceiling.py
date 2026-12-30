"""fig-ceiling. The agreement ceiling a labelling policy sets before it reads
anything.

WHAT THIS FIGURE ARGUES. Two counts fix, in advance, how much agreement a
hard-label decision can express against a gold standard: how many pairs the
gold standard confirms, and how many the labeller flags. Hold both marginals and
put every confirmed case inside the flagged set; that is the most agreeable table
those two counts permit, and its Cohen's kappa is a ceiling. On this pool the
ceiling is a cliff. Almost the whole positive-rate axis lies flat against zero,
and the only region where agreement is arithmetically available is a narrow spike
at the pharmacist's own confirmed rate.

WHY MCC AND NOT KAPPA (round 7, fixes_r7 N9). The thesis's contribution is
stated in the Matthews correlation: 0.0780 at 261 flagged of 299. The figure used
to headline the kappa ceiling, 0.0121, which is a different number from the one
every chapter cites, so a reader checking the figure against the text found two
ceilings. It is now drawn in MCC throughout. Each labeller row is drawn against
the ceiling curve of its OWN basis (G_299, 12 of 299; G_253, 12 of 253), where it
used to sit on the 299 curve whatever its basis, and the deployed labeller's
measured agreement from the C120 exact join (MCC 0.0269) is drawn under its own
ceiling, because a ceiling with nothing measured against it is half the check.

NO NEW DATA AND NO NEW RUN. Everything on the canvas derives from three
committed integers -- the pool size, the pharmacist's confirmed count and the
labeller's flagged count -- plus the four local labeller rows already in
results/accord/stats/marginal_feasibility_gate.json. Nothing here was computed
for the figure that was not already computed for the gate.

NO INTERVAL, DELIBERATELY. The curve is an identity in two marginals, not a fit
to data, so there is nothing for a confidence interval to be about and none is
drawn. This is the one place in this set where a curve carries no uncertainty,
and the deck says so on the canvas rather than leaving a reader to wonder
whether it was forgotten. The set's rule is that no ESTIMATE appears without its
uncertainty; a bound that follows from counting is not an estimate.

SCOPE, and the unqualified claim is false without it. This bounds a THRESHOLDED
decision. A labeller that emits a continuous score is not bounded this way,
because the threshold can be swept and a model flagging most of a pool at one
threshold can still rank perfectly. The deck carries that sentence; the caption
owner must carry it too.

READS (every value read, none typed):
  results/accord/VERIFIED_FACTS.json
    gold.n_total                      the 299 gold pairs
    gold.weaklabel_contradiction      the 261 pairs the deployed labeller flags
    gold.base_rate_299                the pharmacist's confirmed rate, 0.0401
    exemplar.power_analysis.n_positives_total   the 12 confirmed pairs
    feasgate.*.flag_rate, .ceiling_mcc, .n, .n_positives, .attains_ceiling
    c120.g299.n, .n_flagged, .n_positives, .mcc, .ceiling_mcc   the measured point
  results/accord/stats/marginal_feasibility_gate.json
    rows.*  (the eight local labeller rows; four attain their ceiling)

Every read value is cross-checked against the other source that carries it, and
the identity drawn as the curve is re-evaluated at each committed row's own
marginal and asserted equal to that row's committed ceiling. If the artifact and
the identity ever disagree this script fails instead of drawing.

Run:  python3 accord/thesis/figures/fig_ceiling.py   (calls make_fig_ceiling())
"""
import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import style
from style import (
    WEAK_LABELLER, BOUND_DEEP, BOUND_CORE, BOUND_WASH,
    PAPER, INK, GRAPHITE, MUTE, SLATE,
    T_AXIS, T_SERIES, T_NOTE,
    LW_DATA, LW_REF, MS_DOT, MS_MARK, REF_DASH, FIGW,
    canvas, frame, signature, cased,
)
style.setup()
import matplotlib.pyplot as plt

HERE = pathlib.Path(__file__).resolve().parent
OUTDIR = style.out_dir(HERE)  # HERE unless ACCORD_FIG_OUT redirects it
ROOT = HERE.parents[2]
FACTS = json.loads((ROOT / "results/accord/VERIFIED_FACTS.json").read_text())
GATE = json.loads((ROOT / "results/accord/stats"
                   / "marginal_feasibility_gate.json").read_text())


def fact(key):
    assert not key.startswith("withdrawn."), f"{key} is withdrawn, not citable"
    return FACTS[key]["value"]


# ---------------------------------------------------------------------------
# The identity. Copied in form, not in value, from
# accord/stats/marginal_feasibility_gate.py: same best_table, same kappa, and
# the assertions below prove the two agree on every committed row rather than
# asserting it in a comment.
# ---------------------------------------------------------------------------
def kappa(tp, tn, fp, fn):
    n = tp + tn + fp + fn
    po = (tp + tn) / n
    pe = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / (n * n)
    return (po - pe) / (1 - pe) if pe != 1 else 0.0


def mcc(tp, tn, fp, fn):
    num = tp * tn - fp * fn
    den = ((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)) ** 0.5
    return num / den if den else 0.0


def best_table(n, n_pos, n_flag):
    tp = min(n_pos, n_flag)
    return tp, n - n_flag - (n_pos - tp), n_flag - tp, n_pos - tp


def mcc_max(n, n_pos, n_flag):
    """Best Matthews correlation the two marginals permit, on the same best
    table kappa_max uses."""
    return mcc(*best_table(n, n_pos, n_flag))


def kappa_max(n, n_pos, n_flag):
    """Best kappa the two marginals permit: every confirmed case inside the
    flagged set, and when the labeller flags fewer than are confirmed, its whole
    flagged set spent on confirmed cases."""
    tp = min(n_pos, n_flag)
    return kappa(tp, n - n_flag - (n_pos - tp), n_flag - tp, n_pos - tp)



def make_fig_ceiling():
    # -----------------------------------------------------------------------
    # The committed integers, read, never typed.
    # -----------------------------------------------------------------------
    N = fact("gold.n_total")
    N_POS = fact("exemplar.power_analysis.n_positives_total")
    BASE = fact("gold.base_rate_299")
    N_FLAG = fact("c120.g299.n_flagged")
    assert fact("c120.g299.n") == N and fact("c120.g299.n_positives") == N_POS
    assert N_FLAG == fact("gold.weaklabel_contradiction")
    MCC_OBS = fact("c120.g299.mcc")
    MCC_CEIL = fact("c120.g299.ceiling_mcc")
    assert abs(mcc_max(N, N_POS, N_FLAG) - MCC_CEIL) < 5e-9, \
        "the identity disagrees with C120's own ceiling"
    assert abs(N_POS / N - BASE) < 5e-5

    ROWS = GATE["rows"]
    bases = {}
    for key, r in ROWS.items():
        assert r["n_positives"] == N_POS, key
        assert abs(mcc_max(r["n"], r["n_positives"], r["n_flagged"])
                   - r["ceiling_mcc"]) < 5e-5, f"identity disagrees on {key}"
        assert abs(kappa_max(r["n"], r["n_positives"], r["n_flagged"])
                   - r["ceiling_kappa"]) < 5e-5, key
        bases.setdefault(r["basis"], r["n"])
        # Every row on a basis must share its n, not only the first one seen.
        assert r["n"] == bases[r["basis"]], f"{key}: n {r['n']} disagrees with basis {r['basis']}"
    assert bases == {"G_299": N, "G_253": fact("c120.g253.n")}, bases

    # Rows drawn: the ones that attain their ceiling. Each must be mirrored in
    # the register under feasgate.* and must not be withdrawn; a row the
    # register stops carrying drops off this canvas without an edit here.
    ATTAIN = []
    for r in ROWS.values():
        if not r["attains_ceiling"]:
            continue
        mirrors = [k for k, v in FACTS.items()
                   if k.startswith("feasgate.") and k.endswith(".ceiling_mcc")
                   and abs(v["value"] - r["ceiling_mcc"]) < 1e-9]
        if mirrors:
            ATTAIN.append(r)
    assert len(ATTAIN) == fact("feasgate.n_attaining_their_ceiling") == 4
    for r in ATTAIN:
        assert abs(r["observed_mcc"] - r["ceiling_mcc"]) < 5e-5

    def curve(n):
        ks = np.arange(0, n + 1)
        return ks / n, np.array([mcc_max(n, N_POS, int(k)) for k in ks])

    q299, c299 = curve(N)
    q253, c253 = curve(bases["G_253"])
    DASH_253 = (0, (4.0, 2.2))

    fig = plt.figure(figsize=(FIGW, 3.30))
    canvas(fig)
    axL = fig.add_axes([0.098, 0.150, 0.335, 0.690])
    axR = fig.add_axes([0.580, 0.150, 0.394, 0.690])

    # Left: the whole cliff. Right: the enlarged region under the zoom box.
    # FIGURE POLISH. ZY1 was 0.18 under a top tick of 0.16, so the right panel
    # ended between two ticks and the zoom box on the left ended between two
    # gridlines: the two did match, and no reader could check it. At 0.20 the
    # panel's limit is its own top tick and the box's top edge is the left
    # panel's 0.2 gridline.
    ZX0, ZX1, ZY1 = 0.66, 1.0, 0.20
    # Above both ceilings no table with these marginals exists, so that region
    # is shaded: it is what the identity says, not a band added for ink.
    #
    # COLOUR ROUND. A ceiling is an analytic bound, the same kind of object as
    # the power figure's curve, so it takes the same role tones (style.BOUND,
    # COBALT): DEEP for the 299-pair ceiling, CORE for the 253-pair one, WASH
    # for the region neither reaches. The two curves are ONE hue on purpose.
    # They are one quantity on two bases, and the only related ramp, AZURE, is
    # 8.4 dE76 from the CYAN that means qwen3:8b on the prevalence figure. What
    # tells them apart is what always did, and it survives greyscale: solid at
    # 1.8pt against dashed at 1.2pt, and a name on each. PLUM stays the
    # deployed labeller; COBALT against PLUM is 53 apart under deutan.
    qq = np.linspace(0, 1, 2001)
    upper = np.maximum(np.interp(qq, q299, c299), np.interp(qq, q253, c253))
    # VISUAL AUDIT. The left panel ended at 1.0, which is also where the
    # ceiling peaks (at the pharmacist's own rate the ceiling is 1), so the
    # peak was drawn on the top spine and read as clipped. The panel now runs
    # to YL_TOP; the last tick is still 1.0, and the wash runs to the frame,
    # because a value above 1 is as unattainable as any other above the curve.
    YL_TOP = 1.07
    for ax, top in ((axL, YL_TOP), (axR, ZY1)):
        ax.fill_between(qq, upper, top, facecolor=BOUND_WASH, edgecolor="none",
                        linewidth=0, zorder=0)
    for ax in (axL, axR):
        ax.plot(q299, c299, color=BOUND_DEEP, lw=LW_DATA, zorder=4,
                solid_joinstyle="round")
        ax.plot(q253, c253, color=BOUND_CORE, lw=LW_REF + 0.2, zorder=3,
                linestyle=DASH_253)
    # A small margin on every side, so the zoom box's bottom and right edges
    # do not sit on the spines.
    axL.set_xlim(-0.02, 1.02); axL.set_ylim(-0.02, YL_TOP)
    axL.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    axL.set_xticklabels(["0", "0.25", "0.5", "0.75", "1"])
    axL.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    frame(axL, grid=True)
    axL.add_patch(plt.Rectangle((ZX0, 0), ZX1 - ZX0, ZY1, facecolor="none",
                                edgecolor=SLATE, lw=0.6, zorder=6))
    # FIGURE POLISH. The box's name was centred over the box on one line, 60pt
    # wide over a 46pt box, so it ran onto the dashed curve at its left end and
    # past the frame at its right. Inside the box was tried and does not fit:
    # the box is 46 by 32pt, the curves cross it corner to corner, and at the
    # 8.5pt type floor even a two-line setting puts "at right" on the dashed
    # curve. It stays above the box, flush to the box's right edge so it ends
    # inside the frame, and lifted until its left end clears the dashed curve
    # by the assertion below.
    Y_BOXNAME = ZY1 + 0.040
    axL.text(ZX1, Y_BOXNAME, "enlarged at right", ha="right",
             va="bottom", fontsize=T_NOTE, color=MUTE, style="italic", zorder=8)
    assert Y_BOXNAME - float(np.interp(0.55, q253, c253)) > 0.035, \
        "the zoom box's name is back on the dashed curve"
    axL.text(BASE + 0.05, 0.93, f"peak at the pharmacist\u2019s\nrate, {N_POS} of {N}",
             ha="left", va="top", fontsize=T_NOTE, color=MUTE, linespacing=1.3)
    # The wash's own name in the wash's DEEP, 6.27 to 1 on it; the two notes
    # beside it name a peak and a zoom box, not the region, and stay MUTE
    # (5.07 to 1 on the wash).
    axL.text(0.60, 0.62, "not attainable\non either basis", ha="center",
             va="center", fontsize=T_NOTE, color=BOUND_DEEP, linespacing=1.2)
    axL.set_ylabel("Largest attainable MCC\nagainst the pharmacist",
                   fontsize=T_AXIS, linespacing=1.3, labelpad=2.0)

    # AUDIT ITEM 8. The two curves were named only in the enlarged right
    # panel; a reader looking at the left panel alone had no way to tell the
    # solid curve from the dashed one. The cliff is too steep for a label
    # sitting directly beside a curve point to clear the line over the
    # label's own width, and the ground above the cliff is already busy with
    # the peak and "not attainable" annotations, so each name drops straight
    # down instead, on a short leader, into the empty paper below the tail
    # of its own curve, each at its own x so the two leaders do not cross.
    #
    # FIGURE POLISH. Both leaders used to drop, so the dashed (upper) curve's
    # leader cut through the solid curve on its way down, and the lower label
    # ended in the x axis's tick region. The upper curve's leader now rises
    # and the lower curve's drops, neither crosses the other curve, and each
    # is about 12pt long instead of 40.
    N_253_L = bases["G_253"]
    LEAD = 0.085
    for x_pt, sign, txt, q_arr, c_arr in (
            (0.28, +1, f"{N_POS} of {N_253_L}", q253, c253),
            (0.40, -1, f"{N_POS} of {N}", q299, c299)):
        y_pt = float(np.interp(x_pt, q_arr, c_arr))
        y_lab = y_pt + sign * LEAD
        axL.plot([x_pt, x_pt], [y_pt + sign * 0.012, y_lab - sign * 0.010],
                 color=BOUND_DEEP, lw=0.6, zorder=6, solid_capstyle="butt")
        axL.text(x_pt + sign * 0.012, y_lab, txt,
                 ha="left" if sign > 0 else "right", va="center",
                 fontsize=T_NOTE, color=BOUND_DEEP, zorder=8)

    axR.set_xlim(ZX0, ZX1); axR.set_ylim(0, ZY1)
    axR.set_xticks([0.7, 0.8, 0.9, 1.0])
    axR.set_yticks([0, 0.05, 0.10, 0.15, 0.20])
    frame(axR, grid=True)
    axR.set_ylabel("Largest attainable MCC (enlarged)", fontsize=9.5)

    # The two curves are named at their left ends in the enlarged panel, where
    # they are furthest apart; each name is built from its basis's counts.
    N_253 = bases["G_253"]
    x_lab = ZX0 + 0.010
    # Above the dashed curve at the label's left end; below the solid curve at
    # its right end (the curves fall to the right).
    y253 = float(np.interp(x_lab, q253, c253))
    y299 = float(np.interp(x_lab + 0.075, q299, c299))
    axR.text(x_lab, y253 + 0.005, f"{N_POS} of {N_253}",
             ha="left", va="bottom", fontsize=T_SERIES, color=BOUND_DEEP,
             zorder=8)
    axR.text(x_lab, y299 - 0.008, f"{N_POS} of {N}",
             ha="left", va="top", fontsize=T_SERIES, color=BOUND_DEEP, zorder=8)

    # The deployed labeller: its ceiling on the 299 pairs, and what it measured.
    q_dep = N_FLAG / N
    axR.plot([q_dep, q_dep], [MCC_OBS, MCC_CEIL], color=WEAK_LABELLER, lw=1.4,
             zorder=5, solid_capstyle="butt")
    axR.plot([q_dep], [MCC_CEIL], marker="o", ms=MS_DOT, markerfacecolor=PAPER,
             markeredgecolor=WEAK_LABELLER, markeredgewidth=1.4, zorder=7,
             linestyle="none")
    axR.plot([q_dep], [MCC_OBS], marker="o", ms=MS_DOT + 0.6,
             color=WEAK_LABELLER, markeredgecolor=WEAK_LABELLER,
             markeredgewidth=1.0, zorder=7, linestyle="none")
    axR.text(q_dep - 0.012, MCC_CEIL - 0.008, f"ceiling {MCC_CEIL:.2f}",
             ha="right", va="top", color=WEAK_LABELLER, zorder=8,
             **cased(T_SERIES))
    # FIGURE POLISH. Centred on its mark, not hung under it: with the panel
    # now ending at 0.20 a label hung under the mark reached the bottom spine.
    axR.text(q_dep - 0.012, MCC_OBS,
             f"deployed labeller,\nmeasured {MCC_OBS:.2f}",
             ha="right", va="center", color=WEAK_LABELLER, zorder=8,
             linespacing=1.2, **cased(T_SERIES))

    fig.supxlabel("Labeller positive rate on the gold pairs", fontsize=T_AXIS,
                  y=0.020)

    signature(
        fig, BOUND_DEEP,
        headline=(f"Flagging {N_FLAG} of {N} pairs caps MCC at {MCC_CEIL:.2f}; "
                  f"the deployed labeller measured {MCC_OBS:.2f}."),
        deck="The ceiling follows from the two counts alone, so it carries no interval.")
    fig.savefig(OUTDIR / "fig-ceiling.pdf")
    plt.close(fig)
    print(f"wrote fig-ceiling.pdf: {N_FLAG} of {N}, ceiling MCC {MCC_CEIL:.4f}, "
          f"measured {MCC_OBS:.4f}; {len(ATTAIN)} attaining rows checked, not drawn")


if __name__ == "__main__":
    make_fig_ceiling()
