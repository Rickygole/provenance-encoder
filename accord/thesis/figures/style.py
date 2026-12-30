"""The v3 visual system for the bound thesis figures.

This module is the ONLY file in the repository permitted to contain a colour
literal. Every drawing script imports from here; the notebook's setup and
palette cells are generated from here; tools/check_parity.py makes any drift a
build failure rather than a proofreading job.

WHAT v3 OVERTURNED. The v2 docstring that used to live here was a
specification, and a maintainer who reads it will restore v2 behaviour by
reflex. It is deleted. The rules it stated that are now DEAD:

    left and bottom spines only        -> all four spines, boxed
    a spine only on a measuring axis   -> closure replaces extent
    no bold anywhere                   -> bold in SOLID chips and claim numerals
    nothing above 9pt                  -> 11pt headline, 22pt claim numeral
    bars carry no outline              -> bars take a 1.0pt DEEP outline
    colour reserved for marks          -> colour is a carrying channel
    no figure carries a title          -> every figure carries a finding headline
    DejaVu Serif pinned                -> STIXGeneral pinned

WHAT v3 ITSELF GOT WRONG, and the author struck out. v3 opened with a 3pt
coloured rule flush to the top edge of every canvas and called it "the rule that
makes twelve figures one set". It did not. Read on the page it is a red line
hanging off the top border with nothing under it but white, and the author asked
for it off figures 2, 4, 7, 9, 10, 11 and 12 by name. It is gone from all twelve,
because a set in which six figures carry a coloured rule and six do not is worse
than either. signature() survives and still sets the headline and the deck; it
just no longer draws a bar, and the 3pt it occupied is given back to the
headline. Nothing in this module now claims the bar unifies the set: the claim
was false and a maintainer who found it here would put the bar back.

WHAT SURVIVED, unchanged and absolute:

    No legends. Series are labelled at their own mark in their own DEEP tone.
    No point estimate without its uncertainty. A thesis about instruments that
      mislead cannot itself present a bare number.
    Intervals come from committed data only: a confidence interval already in a
      result file, or a closed-form Wilson interval on counts already in a
      result file. Spread is never invented to fill a gap in the record.
    A point estimate with no committed interval is drawn in its hue's BARE
      stop, so the bareness is in the mark and not only in the caption.
    No alpha. Anywhere. Every translucent effect is a precomputed tint hex;
      transparency is unpredictable across the PDF backend, the notebook's
      inline PNG and the printer.
    Leader lines are allowed, thin and short, where a label cannot sit
      adjacent to its mark without covering data (the power figure's three
      points). A reference or chance line is always labelled on the canvas.
    No plate. The rounded PLATE_EDGE enclosure is no longer drawn on any
      schematic; plate() is kept only so a retired generator still imports.
    No en dash, em dash or U+2212 on any canvas. No file name, register key or
      repository path on any canvas.

THE ROLE MAP (critique round, supersedes the per-entity hues below wherever
they disagree). One mapping, used by every bound figure:

    SCARLET        a failed check or an unsupported reading, and nothing else
    PLUM_DEEP      the deployed weak labeller (#971D6B)
    AMBER DEEP/CORE the detector ensemble (#714B00 / #F5A300)
    MAGENTA / VIOLET / CYAN
                   the three public models, llama3:8b, granite3.3:8b and
                   qwen3:8b in that order (COLOUR ROUND and HUE COLLISION
                   ROUND, below). Each keeps
                   the marker and dash pattern it had as a neutral
                   (PUBLIC_MODEL_MARK), because every DEEP stop sits at one
                   lightness and hue alone is nothing in greyscale.
    COBALT         on a plot, an analytic bound: the minimum detectable AUROC
                   curve in the power figure, the two ceiling curves and the
                   unattainable region in the ceiling figure. DEEP for the
                   line, WASH for a region no table can reach. On a
                   schematic COBALT is still the extraction stage (cohort
                   flow: TINT node, DEEP stroke and count). That is a second
                   use of one ramp and is stated as one: a schematic stage
                   and a plot bound are two registers, as SCARLET's state and
                   claim already are, and the two never share a canvas.
    EMERALD        the pharmacist's annotation
    AZURE_WASH / PLATE_EDGE
                   the exemplar schematic's two note columns, nursing note and
                   discharge summary. Grounds only, stroked in neutral SLATE,
                   so no ramp's DEEP or CORE appears and no identity is
                   spent. The discharge column was TANGERINE_TINT, an orange
                   that read as the ensemble's AMBER two figures before the
                   ensemble is drawn (HUE COLLISION ROUND); it is now the
                   neutral blue-grey the structure family already holds at
                   TINT depth. The two grounds are 0.201 apart in relative
                   luminance (0.8006 against 0.5998), so the columns are two
                   greys in print, where two WASH stops would be one.
    MIST           the neutral region fill on a plot: the detectable region of
                   the power figure, the detectable bands of the forest, and
                   the over-prediction wedge. The power figure and the forest
                   now shade the SAME kind of region, what IS detectable at
                   the stated power, in the SAME tone, and each says so on its
                   canvas; the power figure used to shade the opposite side in
                   COBALT_WASH, so the two figures' shading meant opposite
                   things a page apart. COBALT_WASH is left with one meaning,
                   the side of an analytic bound nothing can reach (the
                   ceiling figure). MIST is also the schematics' neutral node
                   fill.
    FOG            retired from the bound set (#F2F2F2). At 0.89 against
                   paper it did not read under a dashed boundary, and it was
                   the one pure-neutral grey in a structure family that is
                   blue-grey throughout. Kept so retired generators import.

COLOUR ROUND. The author asked for more colour in the bound set, which the
critique round had taken close to monochrome. What came back, and why:

    The three public models are hues again, the three they wore in v3.
      llama3:8b is MAGENTA because it is the same model as the deployed weak
      labeller (PLUM) under another prompt on another pool: same model, same
      family, the rule gpt4o_fewshot already follows. MAGENTA and PLUM are 8.4
      dE76 apart at DEEP by design and must never share an axes.
    HUE COLLISION ROUND. granite3.3:8b was TANGERINE, 9.7 dE76 from the
      ensemble's AMBER at DEEP and 17.7 at CORE. The colour round stated that
      as a known near-collision and argued the two never share a figure. A
      visual audit of the bound set overruled it: at print size the brown
      line and orange square of granite3.3:8b on the prevalence figure and
      the brown line and orange dot of the ensemble on the forest are one
      hue, two figures apart, and one hue must mean one thing across the
      set. granite3.3:8b is now VIOLET, a ramp added for it at CIELAB hue
      angle 316 and used for nothing else. An olive green at hue 118 was
      measured and rejected: 33.0 from AMBER at DEEP for a normal reader but
      3.8 under protan and 4.9 under deutan, which rebuilds the same
      collision for a red-green reader. VIOLET, dE76 at DEEP then CORE:
      AMBER 104.5 / 134.3, PLUM 36.8 / 38.2, SCARLET 98.4 / 111.1, COBALT
      32.5 / 36.3, EMERALD 103.9 / 121.4, MAGENTA 44.2 / 47.8, CYAN 70.5 /
      74.9. Against AMBER it stays 93 or more at DEEP under protan and
      deutan and 23.4 under tritan. Its nearest neighbour is COBALT (4.6
      under protan at DEEP), which on a plot is only ever a bound curve and
      its region, never a marker with an interval, and never on the
      prevalence canvas.
    Measured for the three model hues, Machado (2009) severity 1.0, minimum
      pairwise dE76: DEEP normal 44.2, protan 10.3, deutan 22.5, tritan 43.7;
      CORE normal 47.8, protan 25.7, deutan 12.4, tritan 62.6. The protan DEEP
      figure is the MAGENTA/CYAN pair and the deutan CORE figure is the
      VIOLET/CYAN marker faces, a square against a triangle; both are why
      marker and dash are kept.
      COBALT against PLUM, the ceiling figure's pair: DEEP normal 55.3, protan
      31.3, deutan 53.2, tritan 79.8. (EMERALD was considered for the ceiling
      curves, which are drawn on the pharmacist's gold bases, and rejected:
      16.0 against PLUM under deutan.)
    At most three hues plus neutrals on any one canvas.

THE COLOUR MODEL. Every hue is a four-stop ramp and the stop determines the
job. Identity lives in DEEP and CORE only; TINT and WASH are structural ground
and carry no entity meaning. That is what lets a schematic fill nine boxes with
COBALT_TINT without any reader thinking those boxes are GPT-4o.

    DEEP   text on paper; strokes on TINT fills; solid fills carrying white
           text. Relative luminance ~0.085, which buys >= 7.7:1 both for the
           hue as text on white AND for white text on the hue as a fill.
    CORE   the mark: dots, lines, bars, arrows, strokes on DEEP.
    TINT   area fills, ground bands, phase bands, region shading. INK on it.
    WASH   very light grounds, second-order regions, band interiors.
    BARE   a point estimate with no committed interval.

Three legal fill/stroke pairings and no others:

    F1 TINT PANEL   X_TINT fill, X_DEEP stroke 1.5pt, INK text
    F2 SOLID CHIP   X_DEEP fill, X_CORE stroke 1.4pt, PAPER text, bold allowed
    F3 WASH GROUND  X_WASH fill, no stroke, INK or X_DEEP text

A CORE stop is never an area fill. A TINT never carries white text.

SCARLET has one semantic: the failure this thesis is reporting, the exact mark
where the instrument or the pipeline is broken. Budget is at most one saturated
scarlet element (CORE or DEEP) per AXES, not per canvas. SCARLET_TINT and
SCARLET_WASH are grounds and sit outside the budget. On a schematic scarlet
encodes a STATE, and a state is data, so it repeats; on a plot it is a single
claim mark. That is the only bifurcation in the system.

COLOUR-BLIND SAFETY, measured. Machado (2009) at severity 1.0, minimum pairwise
dE76 across the six hues plus SLATE: normal 32.6, protan 21.2, deutan 14.7,
tritan 15.0. Greyscale ladder of the CORE stops, minimum adjacent gap 8.9:
COBALT 73.9, SCARLET 82.8, PLUM 96.3, EMERALD 113.1, SLATE 136.9, AZURE 146.0,
AMBER 168.9. The deutan EMERALD/SLATE pair is the weakest link and is handled
structurally, not chromatically: SLATE is only ever a dashed hairline or a
small open seed dot, and never takes the same mark type as an entity hue on the
same axes.
"""
import os
import pathlib

import matplotlib
matplotlib.use("Agg")


def out_dir(default):
    """Directory a generator writes its PDFs into: `default` (this directory,
    where the committed figures live) unless ACCORD_FIG_OUT names another one.
    The deep gate's figure pass sets it to a temporary directory, so checking
    that the figures rebuild never rewrites the committed PDFs it compares
    against."""
    d = pathlib.Path(os.environ.get("ACCORD_FIG_OUT") or default)
    d.mkdir(parents=True, exist_ok=True)
    return d
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.patheffects as mpe
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
from matplotlib.patches import ArrowStyle


# ---------------------------------------------------------------------------
# 1. THE RAMPS
# ---------------------------------------------------------------------------
class Ramp:
    """One hue, four stops plus BARE. Immutable by convention."""

    __slots__ = ("name", "DEEP", "CORE", "TINT", "WASH", "BARE")

    def __init__(self, name, deep, core, tint, wash, bare):
        self.name = name
        self.DEEP, self.CORE, self.TINT, self.WASH, self.BARE = (
            deep, core, tint, wash, bare)

    def __repr__(self):
        return f"<Ramp {self.name}>"

    def asdict(self):
        return {"DEEP": self.DEEP, "CORE": self.CORE, "TINT": self.TINT,
                "WASH": self.WASH, "BARE": self.BARE}


#                name       DEEP       CORE       TINT       WASH       BARE
COBALT = Ramp("COBALT",  "#0A4DB1", "#0B53C0", "#BDD0EE", "#DEE8F7", "#98B6E4")
AZURE = Ramp("AZURE",    "#20577D", "#3FA9F5", "#A1D5FA", "#D1EBFD", "#78C2F8")
EMERALD = Ramp("EMERALD", "#005F44", "#00A97A", "#98DCC9", "#CEEFE5", "#75D0B7")
AMBER = Ramp("AMBER",    "#714B00", "#F5A300", "#F9C765", "#FCE4B6", "#F6AC1A")
PLUM = Ramp("PLUM",      "#971D6B", "#C3268A", "#EEC2DE", "#F7E1EF", "#E296C6")
SCARLET = Ramp("SCARLET", "#A41704", "#D81E05", "#F5C2BC", "#FAE2DF", "#EE9A8F")

# MAGENTA, TANGERINE and CYAN are the three public models' hues on the
# prevalence figure (COLOUR ROUND in the docstring). The critique round had
# replaced them with neutral tones; marker and line style survive from that
# round, so the series still separate in greyscale.
MAGENTA = Ramp("MAGENTA", "#8E1257", "#E0218A", "#F6C4DF", "#FBE6F1", "#EE8CC0")
TANGERINE = Ramp("TANGERINE", "#7A4200", "#FF8A00", "#FFCC8F", "#FFE9D2", "#FFAE52")
CYAN = Ramp("CYAN",      "#0A5570", "#00A6D6", "#A8DEEF", "#D6F0F8", "#63C6E4")
# VIOLET is granite3.3:8b (HUE COLLISION ROUND in the docstring). Built in the
# same five-stop form at CIELAB hue angle 316: DEEP at L* 35.1 (relative
# luminance 0.085, the set's DEEP level), CORE at L* 55, TINT 0.623, WASH
# 0.801, BARE 0.438. TANGERINE stays defined because the retired
# fig_frontier.py imports it; no live figure draws it.
VIOLET = Ramp("VIOLET",  "#782CA6", "#B060DE", "#E0C6EC", "#F0E3F6", "#CCA1E1")

RAMPS = {r.name: r for r in (COBALT, AZURE, EMERALD, AMBER, PLUM, SCARLET,
                             MAGENTA, TANGERINE, CYAN, VIOLET)}

# Flat names, because a drawing script reads better as SCARLET_DEEP than as
# SCARLET.DEEP inside an f-string-heavy layout block.
COBALT_DEEP, COBALT_CORE, COBALT_TINT, COBALT_WASH, COBALT_BARE = (
    COBALT.DEEP, COBALT.CORE, COBALT.TINT, COBALT.WASH, COBALT.BARE)
AZURE_DEEP, AZURE_CORE, AZURE_TINT, AZURE_WASH, AZURE_BARE = (
    AZURE.DEEP, AZURE.CORE, AZURE.TINT, AZURE.WASH, AZURE.BARE)
EMERALD_DEEP, EMERALD_CORE, EMERALD_TINT, EMERALD_WASH, EMERALD_BARE = (
    EMERALD.DEEP, EMERALD.CORE, EMERALD.TINT, EMERALD.WASH, EMERALD.BARE)
AMBER_DEEP, AMBER_CORE, AMBER_TINT, AMBER_WASH, AMBER_BARE = (
    AMBER.DEEP, AMBER.CORE, AMBER.TINT, AMBER.WASH, AMBER.BARE)
PLUM_DEEP, PLUM_CORE, PLUM_TINT, PLUM_WASH, PLUM_BARE = (
    PLUM.DEEP, PLUM.CORE, PLUM.TINT, PLUM.WASH, PLUM.BARE)
SCARLET_DEEP, SCARLET_CORE, SCARLET_TINT, SCARLET_WASH, SCARLET_BARE = (
    SCARLET.DEEP, SCARLET.CORE, SCARLET.TINT, SCARLET.WASH, SCARLET.BARE)

# ---------------------------------------------------------------------------
# 2. STRUCTURE TONES. No identity, ever.
# ---------------------------------------------------------------------------
PAPER = "#FFFFFF"      # 1.0000
INK = "#16181D"        # 0.0091  17.76:1   text, spines, ticks
GRAPHITE = "#2E3440"   # 0.0341  12.49:1   connectors; a MEASURED non-entity
MUTE = "#5A6072"       # 0.1175   6.27:1   secondary annotation text
SLATE = "#7C8AA5"      # 0.2518   3.48:1   reference lines, seed dots, stubs
MIST = "#DCE3EE"       # 0.7633            neutral structural ground
HAIR = "#EAEDF3"       # 0.8453            the one optional value grid
PLATE_EDGE = "#C4CCDA" # 0.5998  hairline separators; the exemplar's discharge ground
FOG = "#F2F2F2"        # 0.8879            retired region fill; plots use MIST

STRUCTURE = {"PAPER": PAPER, "INK": INK, "GRAPHITE": GRAPHITE, "MUTE": MUTE,
             "SLATE": SLATE, "MIST": MIST, "HAIR": HAIR,
             "PLATE_EDGE": PLATE_EDGE, "FOG": FOG}

# The single machine-readable source of every hex in the document.
PALETTE = {name: r.asdict() for name, r in RAMPS.items()}
PALETTE["STRUCTURE"] = dict(STRUCTURE)

# ---------------------------------------------------------------------------
# 3. THE ENTITY MAP. An entity that appears on more than one figure is the same
# hue on every one of them.
# ---------------------------------------------------------------------------
ENTITY_HUE = {
    "gpt4o_zeroshot":       COBALT,
    "gpt4o_fewshot":        AZURE,    # same model, other prompt -> same family
    "accord":               AMBER,    # the detector ensemble
    # gpt4o_* are withdrawn hosted rows and are drawn by no live figure, which
    # is what leaves COBALT free to mean an analytic bound on the live plots.
    # The three public models take one hue each and keep their marker and line
    # style (PUBLIC_MODEL_MARK below). llama3:8b is MAGENTA, PLUM's neighbour,
    # because it IS the deployed labeller's model under another prompt.
    # fig_batch2.py's MODEL_HUE and PUBLIC_MODEL_MARK must name the same ramp;
    # check_figure_invariants.py enforces both.
    "llama3_8b":            MAGENTA,
    "weak_labeller":        PLUM,     # drawn in PLUM_DEEP
    "pharmacist_truth":     EMERALD,
    "pretrained_reference": EMERALD,
    "qwen3_8b":             CYAN,
    "granite33_8b":         VIOLET,   # was TANGERINE, which read as AMBER
    "control_model":        EMERALD,
}
# Alpha parameters, coded-corpus counts: measured, but not an entity, so they
# take the structural measurement tone rather than a hue. (The MDE curve used
# to be listed here; it is now a BOUND, below.)
NON_ENTITY_MEASUREMENT = GRAPHITE

# The role map, by name, so a drawing script never chooses a hue for a role.
FAIL = SCARLET                     # failed check or unsupported reading only
WEAK_LABELLER = PLUM.DEEP          # the deployed weak labeller
ENSEMBLE_DEEP, ENSEMBLE_CORE = AMBER.DEEP, AMBER.CORE   # the detector ensemble
# An analytic bound on a plot: the power figure's minimum detectable AUROC and
# the ceiling figure's two ceilings. A limit that follows from counts, not an
# entity and not an estimate. DEEP draws the line and names the region, WASH
# fills the side of the line the design cannot reach.
BOUND = COBALT
BOUND_DEEP, BOUND_CORE, BOUND_WASH = COBALT.DEEP, COBALT.CORE, COBALT.WASH
# The exemplar schematic's two note columns. Grounds only; see the role map.
NURSING_GROUND = AZURE.WASH
# The discharge column was TANGERINE.TINT, an orange a reader took for the
# ensemble's AMBER. It is the structure family's own TINT-depth blue-grey now:
# neutral, 0.201 under AZURE.WASH in relative luminance, INK on it 11.0 to 1.
DISCHARGE_GROUND = PLATE_EDGE
# marker, line style, ramp for each public model. The line and the interval
# take the ramp's DEEP, the marker face its CORE under a DEEP edge.
PUBLIC_MODEL_MARK = {
    "llama3:8b":     ("o", "-", MAGENTA),
    "granite3.3:8b": ("s", (0, (4, 2)), VIOLET),
    "qwen3:8b":      ("^", (0, (1, 1.5)), CYAN),
}
# The name each public model is printed under on a canvas: the display name
# the thesis tables use, not the registry tag the artifacts are keyed by. A
# legend that said llama3:8b beside a table that says Llama 3 8B made a reader
# match two spellings of one model.
PUBLIC_MODEL_NAME = {
    "llama3:8b":     "Llama 3 8B",
    "granite3.3:8b": "Granite 3.3 8B",
    "qwen3:8b":      "Qwen 3 8B",
}

# The prevalence figure's three public models carry hue AND keep the marker and
# dash pattern they had as neutrals. Every DEEP stop sits near L* 35, so in
# greyscale the three lines are one grey and marker and dash do all the work.

# ---------------------------------------------------------------------------
# 4. TYPE SCALE. Every figure is drawn at its printed size (scale 1.0), so a
# drawn point is a page point.
# ---------------------------------------------------------------------------
T_HEADLINE = 11.0      # INK, regular. A finding, never a title.
T_CLAIM = 22.0         # claim DEEP, bold. Only where a directive says so.
T_DECK = 9.5           # MUTE, regular
T_AXIS = 9.5           # INK
T_TICK = 9.0           # INK
T_SERIES = 9.0         # that series' DEEP
T_NOTE = 9.0           # MUTE, italic
T_PANEL = 10.0         # INK, italic
T_CHIP = 9.0           # PAPER, bold
T_FLOOR = 9.0

# ---------------------------------------------------------------------------
# 5. LINE WEIGHTS. The whole set, no exceptions.
# ---------------------------------------------------------------------------
LW_PLATE = 1.0
LW_SPINE = 0.9
LW_GRID = 0.6
LW_DATA = 1.8
LW_REF = 1.0
LW_INTERVAL = 1.5
LW_NODE = 1.5          # F1 schematic node stroke
LW_CHIP = 1.4          # F2 solid chip rim
LW_CONNECTOR = 1.4
LW_BAR = 1.0           # bar outline, NEW in v3

MS_DOT = 6.6
MS_MARK = 6.2          # marker, non-dot
MS_BARE = 6.6          # open, 1.2pt edge in X_BARE
MS_SEED = 3.2          # SLATE, solid

# The headline's top edge, in points below the top edge of the canvas. It was
# 10.0: a 3.0pt signature bar plus a 7.0pt gap. The bar is gone and the 3.0pt it
# held is given back, so the headline sits 7.0pt from the top and every figure
# starts a little higher on the page than it did.
PAD_HEADLINE = 7.0

REF_DASH = (0, (4, 2.4))
ERRBAR = dict(elinewidth=LW_INTERVAL, capthick=LW_INTERVAL, capsize=3.2)
DOT = dict(markersize=MS_DOT)

# ---------------------------------------------------------------------------
# 6. rcParams
# ---------------------------------------------------------------------------
RCPARAMS = {
    "font.family": "serif",
    # STIXGeneral is Times-metric-compatible and ships inside matplotlib's own
    # mpl-data/fonts/ttf, so it renders identically here and in Colab, which
    # was the entire reason DejaVu was pinned. It is also narrower than DejaVu,
    # so every spacing decision already checked has more room, not less.
    "font.serif": ["STIXGeneral"],
    "mathtext.fontset": "stix",
    "font.size": T_TICK,
    "axes.labelsize": T_AXIS,
    "axes.titlesize": T_AXIS,
    "xtick.labelsize": T_TICK,
    "ytick.labelsize": T_TICK,
    "legend.fontsize": T_TICK,
    "pdf.fonttype": 42,
    # A negative tick label must be a hyphen-minus, not U+2212.
    "axes.unicode_minus": False,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.edgecolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    # Boxed. All four spines.
    "axes.spines.top": True,
    "axes.spines.right": True,
    "axes.spines.left": True,
    "axes.spines.bottom": True,
    "axes.linewidth": LW_SPINE,
    "xtick.major.width": LW_SPINE,
    "ytick.major.width": LW_SPINE,
    "xtick.major.size": 3.2,
    "ytick.major.size": 3.2,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "axes.grid": False,
    "grid.linewidth": LW_GRID,
    "grid.color": HAIR,
    "lines.linewidth": LW_DATA,
    "legend.frameon": False,
    "figure.dpi": 150,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
}


def setup():
    plt.rcParams.update(RCPARAMS)


# ---------------------------------------------------------------------------
# 7. MEASURE
# ---------------------------------------------------------------------------
# \textwidth is 433.62pt = 6.014in. Two width classes only.
#
# They were 0.90 and 0.80 of \linewidth. The author asked for every figure to be
# bigger, on ten of the twelve by name, so they are now 0.98 and 0.88: about a
# 9 percent linear increase, and 0.98 rather than 1.00 because a graphic set
# flush to both margins reads as a bleed rather than as a figure. The drawn
# width moves with the printed width and NOT with a scale factor, which is the
# invariant that keeps 9pt type actually 9pt on the page.
TEXTWIDTH_IN = 6.014


def figw(frac):
    """(drawn_width, printed_width) for a given \\linewidth fraction.

    savefig pad is 0.02in per side and canvas() pins the bbox, so
    saved width = drawn + 0.04 = printed exactly.
    """
    printed = frac * TEXTWIDTH_IN
    return printed - 0.04, printed


W98, PRINT_W = figw(0.98)   # 5.8537 drawn, 5.8937 printed
W88, PRINT_W88 = figw(0.88)  # 5.2523 drawn, 5.2923 printed
FIGW = W98                   # the wide class, drawn. Every plot uses it.


def canvas(fig):
    """Pin the saved bounding box to the whole figure.

    savefig crops to the artists, so the width of the file would otherwise
    depend on how far the longest annotation happened to reach and no two
    figures would come out the same measure.
    """
    fig.patches.append(Rectangle((0, 0), 1, 1, transform=fig.transFigure,
                                 fill=False, linewidth=0, edgecolor="none"))


# ---------------------------------------------------------------------------
# 8. THE FRAME SYSTEM. Two enclosures, exactly one per figure.
# ---------------------------------------------------------------------------
def frame(ax, grid=False):
    """Full boxed axes. Replaces v2's lean().

    All four spines at 0.9pt INK, ticks outward. set_bounds() clipping is
    removed everywhere: a closed box cannot be clipped and the two ideas fight.

    grid draws the one optional value grid: True for both axes, or "x" / "y"
    for the one axis the plot is read along. The rule the builder does NOT get
    to decide: a plot read for VALUES gets the grid; a plot read for position
    or shape does not. It is specified per figure.
    """
    for s in ("top", "right", "left", "bottom"):
        ax.spines[s].set_visible(True)
        ax.spines[s].set_linewidth(LW_SPINE)
        ax.spines[s].set_color(INK)
    if grid:
        ax.set_axisbelow(True)
        ax.grid(True, axis="both" if grid is True else grid, color=HAIR,
                linewidth=LW_GRID, zorder=0)
    return ax


def plate(fig):
    """The schematic enclosure: a rounded rectangle covering the full canvas,
    inset 1.5pt from every edge, corner radius 4pt, PAPER fill, PLATE_EDGE
    stroke at 1.0pt. No inner axes box. A plot never gets one."""
    w_in, h_in = fig.get_size_inches()
    ix, iy = 1.5 / (72 * w_in), 1.5 / (72 * h_in)
    p = FancyBboxPatch(
        (ix, iy), 1 - 2 * ix, 1 - 2 * iy,
        boxstyle="round,pad=0,rounding_size=0.010",
        transform=fig.transFigure, facecolor=PAPER, edgecolor=PLATE_EDGE,
        linewidth=LW_PLATE, mutation_aspect=w_in / h_in, zorder=-10,
        clip_on=False)
    fig.patches.append(p)
    return p


def signature(fig, hue_deep, headline=None, deck=None, headline_x=None):
    """The headline block: one line stating what the figure FOUND, never what
    it plots, at T_HEADLINE, so the figure stops reading as an
    inclusion, plus an optional 9.5pt MUTE deck under it.

    It used to draw a 3.0pt bar in hue_deep flush to the top edge as well. That
    bar is gone by the author's instruction, on all twelve figures rather than
    on the seven they named, because half a set with a coloured rule and half
    without is worse than either. hue_deep stays in the signature and is
    deliberately unused: every call site names the figure's dominant hue, that
    naming is the one place each figure declares which hue it is built on, and
    deleting the argument would delete twelve statements of intent to save
    twelve tokens. The 3.0pt the bar held is given back to the headline, which
    now sits PAD_HEADLINE from the top instead of 10.0.
    """
    h_in = fig.get_size_inches()[1]
    y = 1 - PAD_HEADLINE / (72 * h_in)
    x = 0.012 if headline_x is None else headline_x
    if headline:
        fig.text(x, y, headline, ha="left", va="top", fontsize=T_HEADLINE,
                 color=INK, zorder=21)
        # Advance by the headline's real height. A headline may be two lines,
        # and advancing one line height put the deck on top of the second.
        n_lines = headline.count("\n") + 1
        y -= (T_HEADLINE * 1.06 * n_lines) / (72 * h_in)
    if deck:
        fig.text(x, y, deck, ha="left", va="top", fontsize=T_DECK, color=MUTE,
                 zorder=21)
    return y


def panel_label(fig, ax, text):
    """Italic 10pt INK in FIGURE coordinates: x at the axes box's left edge,
    y 5pt above the axes box top edge. Always outside the frame, never inside,
    never in data coordinates. No figure computes this itself."""
    h_in = fig.get_size_inches()[1]
    p = ax.get_position()
    return fig.text(p.x0, p.y1 + 5.0 / (72 * h_in), text, ha="left",
                    va="bottom", fontsize=T_PANEL, style="italic", color=INK,
                    zorder=21)


# ---------------------------------------------------------------------------
# 9. MARKS AND GROUNDS
# ---------------------------------------------------------------------------
# matplotlib's head_width is a HALF-width, and the 1.4pt stroke adds about
# 1.9pt to the rendered width, so the spec's literal (0.62, 0.30) at
# mutation_scale 12 renders 7.2pt long by 9.4pt wide and misses the 6.0-8.5pt
# width gate. These two numbers are the ones that hit the spec's stated target
# of about 7.4pt long by 7.2pt wide: measured 7.2 x 7.6 at scale 12.
_ARROWSTYLE = ArrowStyle("-|>", head_length=0.62, head_width=0.24)


def arrow(ax, xy_from, xy_to, color=GRAPHITE, lw=LW_CONNECTOR, zorder=3,
          mutation_scale=12, **kw):
    """One arrowhead for the whole set. matplotlib's default micro-heads are
    replaced everywhere: this targets a head about 7.4pt long and 7.2pt wide,
    solid-filled in the stroke colour. No script builds one by hand."""
    a = FancyArrowPatch(xy_from, xy_to, arrowstyle=_ARROWSTYLE,
                        mutation_scale=mutation_scale, lw=lw, shrinkA=0,
                        shrinkB=0, joinstyle="miter", capstyle="butt",
                        color=color, zorder=zorder, **kw)
    ax.add_patch(a)
    return a


def chip(ax, x, y, w, h, hue, text, fontsize=T_CHIP, radius=3.0, zorder=6,
         ha="center", stroke=None):
    """F2 SOLID CHIP: X_DEEP fill, PAPER text, bold, no rim.

    hue may be a Ramp or a (fill, rim) pair, so the SLATE/MIST no-verdict state
    can use the same helper without inventing a seventh ramp. The rim is kept in
    the signature and ignored by default: a saturated fill on paper needs no
    outline to hold its shape, and the 1.4pt CORE rim it used to carry made a
    small chip read as a button. Pass stroke= to draw one deliberately.
    """
    if isinstance(hue, Ramp):
        fill, rim = hue.DEEP, hue.CORE
    else:
        fill, rim = hue
    rim = stroke                      # None unless a caller asks for one
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0,rounding_size={radius}", mutation_aspect=1.0,
        linewidth=(LW_CHIP if rim else 0), edgecolor=(rim or "none"),
        facecolor=fill, zorder=zorder,
        clip_on=False))
    tx = x + w / 2 if ha == "center" else x + 6.0
    t = ax.text(tx, y + h / 2, text, ha=ha, va="center", fontsize=fontsize,
                color=PAPER, fontweight="bold", zorder=zorder + 1,
                clip_on=False)
    return t


def node(ax, x, y, w, h, hue_tint, hue_deep, radius=3.0, zorder=4, lw=LW_NODE,
         hatch=None):
    """F1 TINT PANEL: X_TINT fill, X_DEEP stroke 1.5pt. Text is drawn by the
    caller in INK, because a node's text is sometimes two lines at two sizes.

    hatch is None by default (every existing call site). Pass a matplotlib
    hatch string (e.g. '///') when two nodes on the same canvas would
    otherwise sit at nearly the same fill luminance and need a structural,
    not chromatic, way to stay apart in greyscale."""
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0,rounding_size={radius}", mutation_aspect=1.0,
        linewidth=lw, edgecolor=hue_deep, facecolor=hue_tint, zorder=zorder,
        hatch=hatch, clip_on=False)
    ax.add_patch(p)
    return p


def band(ax, x0, x1, tint, zorder=0, axis="x"):
    """F3 WASH/TINT GROUND spanning the full extent of the other axis. No
    stroke, no alpha: the tint hex is precomputed."""
    if axis == "x":
        return ax.axvspan(x0, x1, facecolor=tint, edgecolor="none",
                          linewidth=0, zorder=zorder)
    return ax.axhspan(x0, x1, facecolor=tint, edgecolor="none", linewidth=0,
                      zorder=zorder)


def case(artist, linewidth=2.8):
    """Casing: any text or line sitting on a filled field takes a white stroke
    under it, so it reads against the fill and against the paper both. Applies
    over TINT, WASH and heatmap fields only. Text on a SOLID chip is white and
    is never cased."""
    fx = [mpe.withStroke(linewidth=linewidth, foreground=PAPER)]
    try:
        artist.set_path_effects(fx)
    except AttributeError:
        for a in artist:
            a.set_path_effects(fx)
    return artist


def cased(fontsize=T_SERIES, linewidth=2.8):
    """Kwargs form, for the common `ax.text(..., **style.cased())` call."""
    return dict(fontsize=fontsize,
                path_effects=[mpe.withStroke(linewidth=linewidth,
                                             foreground=PAPER)])


# ---------------------------------------------------------------------------
# 10. STATISTICS
# ---------------------------------------------------------------------------
def wilson_ci(k, n, z=1.959963984540054):
    """Wilson score interval for a binomial proportion. Closed-form and
    deterministic: it needs the two counts and nothing else, which is why it is
    the only interval this set is allowed to add to a figure that does not
    already carry one."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    denom = 1 + z**2 / n
    centre = p + z**2 / (2 * n)
    adj = z * ((p * (1 - p) / n + z**2 / (4 * n**2)) ** 0.5)
    # Clamped to [0, 1] and to the estimate itself. At k = 0 the exact lower
    # bound is 0 and the arithmetic lands a few parts in 10^18 either side of
    # it, which is not a real interval but is enough to make a plotting library
    # refuse a negative error bar.
    lo = min(p, max(0.0, (centre - adj) / denom))
    hi = max(p, min(1.0, (centre + adj) / denom))
    return (lo, hi)


# SGS handbook: with 12pt Times body text, the smallest type allowed in a
# figure is 9pt, so every text artist is raised to 9pt at save time.
import matplotlib.figure as _mfig
import matplotlib.text as _mtext

_MIN_PT = 9.0
_savefig_orig = _mfig.Figure.savefig


def _savefig_min_pt(self, *args, **kwargs):
    self.canvas.draw()
    for t in self.findobj(_mtext.Text):
        if t.get_text() and t.get_fontsize() < _MIN_PT:
            t.set_fontsize(_MIN_PT)
    return _savefig_orig(self, *args, **kwargs)


_mfig.Figure.savefig = _savefig_min_pt
