"""The figure ledger: how a measured number gets from an ablation into a document.

Every figure a document quotes is a `Figure` some producer module in this
directory emits — a key, a raw value and a display format. `python -m ablations`
runs the producers, merges what they emit into `ablations/figures.json` (the
LEDGER: raw value, rendered text, which producer, and the snapshot it was measured
on), and rewrites the value inside every `<span data-fig="KEY">…</span>` in the
documents that quote it. The documents keep a single committed version each: the
key stays in the file, the text inside the span is the current value, and a
re-run's `git diff` shows exactly which figures moved. `pwa/build.mjs` refuses to
build while a span disagrees with the ledger, so a figure cannot reach the site
without the ledger backing it (`pwa/scripts/figures-check.mjs`).

A document also DATES its figures from the ledger: two `data-fig-measured` spans
hold the first and last day on which any figure that document quotes or guards was
measured, computed from the per-key `measured.at` stamps and never typed by hand
(`measured_range`). One overall claim per document, never a date beside a claim.

The ledger holds RAW numbers plus a format per key; the rendered `text` is derived
here and stored beside them only so the build check needs no formatter of its own.
Nothing else should read `text`.

Hard failure is the contract: a producer that cannot find its input, or finds it in
a shape it did not expect, raises rather than emitting a figure from a guess, so a
run doubles as a check on the shipped artifacts it reads. `require` is that
assertion; it is not `assert`, which `-O` strips.
"""

import ast
import datetime
import functools
import hashlib
import json
import math
import os
import re
import sqlite3
import subprocess

from dataclasses import dataclass

from utils.paths import DB_SQLITE, PROJECT_ROOT

LEDGER_PATH = os.path.join(PROJECT_ROOT, "ablations", "figures.json")

# Documents that may quote a figure, repo-relative. The build check scans the same
# two files (pwa/scripts/figures-check.mjs); add a document in both places.
DOCUMENTS = ("pwa/about.html", "docs/methodology.md")

# Cost tiers, cheapest first. A producer declares one; `--tier X` runs every
# producer at X or cheaper. `about` is minutes with no GPU (shipped artifacts, the
# local DB copy, the calibration scripts); `methodology` adds the per-cell /
# torch measurements; `refit` is the panel that retrains arms and is a GPU-day.
TIERS = ("about", "methodology", "refit")

# Keys are dotted lowercase identifiers. The last segment must not look like a
# file suffix, because docs/methodology.md's build-time scope check reads
# `something.txt` in the method chapters as a leaked file name.
_KEY_RE = re.compile(r"^[a-z][a-z0-9_]*(?:\.[a-z][a-z0-9_]*)+$")
_SUFFIX_LOOKALIKES = {"js", "mjs", "py", "json", "npz", "csv", "sql", "cfg", "sgf", "txt"}
SPAN_RE = re.compile(r'<span data-fig="([a-z][a-z0-9_]*(?:\.[a-z][a-z0-9_]*)+)">([^<]*)</span>')

# The dates a document says its figures were measured between, as two spans:
#     <span data-fig-measured="earliest">2026-09-01</span>
#     <span data-fig-measured="latest">2026-09-02</span>
# Each holds a UTC calendar day taken over the ledger's `measured.at` stamps of
# every key THAT DOCUMENT quotes or guards — so the range is the page's own, not
# the ledger's, and it widens whenever one tier is re-run without the others,
# which is the truthful reading (the cheap figures are fresher than the GPU-day
# ones). Nothing measures a date: a measuring run and `--sync` both rewrite these
# from the ledger, and `pwa/scripts/figures-check.mjs` recomputes the same range
# at build time and refuses a document that disagrees.
MEASURED_SPAN_RE = re.compile(r'<span data-fig-measured="(earliest|latest)">([^<]*)</span>')
_AT_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")

# A GUARD is an invisible assertion a document places beside a sentence whose
# wording depends on a figure staying inside a range without quoting it — "and
# nothing else", "a handful", "on N of the K axes". A span keeps a quoted number
# current; a guard is for the prose around it, which no rewriter can fix, so a
# violated guard fails the run and the build until a person rewrites the sentence.
# Syntax, as an HTML comment adjacent to the claim:
#     <!-- fig-guard: KEY OP NUMBER -->        e.g.  some.count == 0
#     <!-- fig-guard: NUMBER OP KEY OP NUMBER -->    e.g.  0.5 <= some.share <= 0.9
# OP is one of == != < <= > >=, evaluated against the ledger's RAW value.
# `pwa/scripts/figures-check.mjs` evaluates the same grammar at build time, and
# the methodology page generator strips the comments before publishing.
GUARD_RE = re.compile(r"<!--\s*fig-guard:\s*(.*?)\s*-->")
_G_NUM = r"-?\d+(?:\.\d+)?"
_G_OP = r"==|!=|<=|>=|<|>"
_G_KEY = r"[a-z][a-z0-9_]*(?:\.[a-z][a-z0-9_]*)+"
_GUARD_EXPR_RE = re.compile(
    rf"^(?:(?P<lo>{_G_NUM})\s*(?P<lop>{_G_OP})\s*)?(?P<key>{_G_KEY})\s*"
    rf"(?:(?P<rop>{_G_OP})\s*(?P<hi>{_G_NUM}))?$")


class AblationError(RuntimeError):
    """A producer met something it did not expect. Never caught inside this package."""


def require(condition, message):
    if not condition:
        raise AblationError(message)


def arm_rates(record):
    """(network rate, field rate) an arm ran at, as its fit recorded them. A
    record without them is refused by `require_production_baseline` before any
    caller reads this."""
    mt = record["metrics"]
    return float(mt["lr_net"]), float(mt["lr_field"])


def file_digest(path):
    """First 16 hex digits of a file's SHA-256 — the bank pins an arm carries."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


# --- the production baseline -----------------------------------------------------
#
# A panel's arms are only ever compared to each other, but a panel is QUOTED as
# evidence about the fit that ships, so its records must have run under the
# production baseline that ships NOW. A record measured under a retired one is
# STALE: its producer refuses it, it is archived to `dev_runs/<panel>.<regime>/`
# (`ablations.archive_panel`) and the panel is re-measured. The config alone
# cannot tell: a shipped arm's config is `{}` under any baseline.
#
# What a record is compared on, per arm:
#
#   RECORDED_KNOBS  read off the record's metrics, where the fit wrote the
#                   EFFECTIVE value it ran with. A record that does not carry
#                   one predates it and reads as stale, never as matching —
#                   there is no default standing in for an unrecorded value.
#   LAYOUT_PINS     the feature layout, read off the record's pins.
#   the held share  per stop unit: (share held aside, calibrated or not).
#   the bank        the taught bank's digests, against the files on disk now.
#   the trainer's   every upper-case constant of TRAINER_SOURCES and every
#   constants       keyword default of `train_mirt.run`, parsed out of the source
#                   at the revision the arm ran (`pins.git`) and compared with
#                   the working tree's. This is what catches a production
#                   change no record carries a key for; a constant missing on
#                   either side counts as changed.
#
# An arm that DECLARES a knob in its config deviates on it deliberately and is
# exempt on that knob alone — which deviations a panel may carry is its
# producer's business (the manifest check, and the `*_may_vary` flags of
# `panel_regime`). Production values come from the source, never from a table
# here, so moving a constant in the trainer moves the baseline with no edit in
# this file.
RECORDED_KNOBS = (
    "epochs", "lr_schedule", "lr_warmup_epochs", "lr_net", "lr_field",
    "shallow_w", "shallow_tau", "ortho_axes", "ortho_axes_detach",
    "teach_detach", "ortho_detach", "v_ridge_ladder", "floor_mode",
    "theta_laplace", "init_base_rate", "random_user_weight",
    "strong_user_weight", "k_axes")
LAYOUT_PINS = ("blocks", "pca_dim", "act_source")
TRAINER_SOURCES = ("pipeline/train_mirt.py", "utils/rating/model_constants.py",
                   "utils/rating/mirt_net.py", "utils/rating/tail_agreement.py",
                   "ablations/ablation_mirt.py")
# Constants of TRAINER_SOURCES that shape nothing the fit computes — printed
# report thresholds, paths. A constant belongs here only when changing it
# cannot change a single output of a run.
NOT_REGIME = frozenset({
    "FLAT_SLOPE", "PROJECT_ROOT", "OUT_DIR", "AXES_DIR", "MOTIF_PROXIES",
    "LABELS", "DEV_RUNS"})
# `run()` keywords that select WHERE a run writes, WHICH draw it makes or what
# it is taught from (pinned separately), not what the fit is.
RUN_NOT_REGIME = frozenset({
    "out_dir", "axes_dir", "bank_proxies", "bank_labels", "seed", "split_seed",
    "pca_seed", "init_seed", "stream_seed", "snapshot_epochs", "stop_epoch",
    "exclude_users", "stop_row_frac", "calibrate", "stop_unit"})
_UNRESOLVED = object()


def _source_text(rel, rev):
    if rev is None:
        path = os.path.join(PROJECT_ROOT, rel)
        if not os.path.exists(path):
            return None
        with open(path, encoding="utf-8") as f:
            return f.read()
    out = subprocess.run(["git", "show", f"{rev}:{rel}"], cwd=PROJECT_ROOT,
                         capture_output=True, text=True)
    return out.stdout if out.returncode == 0 else None


def _const_eval(node, env, depth=0):
    """A constant's value from its AST: literals, names of other constants,
    arithmetic and tuples; anything else is compared by its source text."""
    try:
        return ast.literal_eval(node)
    except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
        pass
    if isinstance(node, ast.Name) and node.id in env and depth < 20:
        return _const_eval(env[node.id], env, depth + 1)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        v = _const_eval(node.operand, env, depth + 1)
        if isinstance(v, (int, float)):
            return -v
    if isinstance(node, ast.BinOp):
        a, b = (_const_eval(node.left, env, depth + 1),
                _const_eval(node.right, env, depth + 1))
        ops = {ast.Add: lambda x, y: x + y, ast.Sub: lambda x, y: x - y,
               ast.Mult: lambda x, y: x * y, ast.Div: lambda x, y: x / y}
        if (type(node.op) in ops and isinstance(a, (int, float))
                and isinstance(b, (int, float))):
            return ops[type(node.op)](a, b)
    if isinstance(node, (ast.Tuple, ast.List)):
        return tuple(_const_eval(e, env, depth + 1) for e in node.elts)
    if (isinstance(node, ast.Call) and ast.unparse(node.func) == "os.path.join"
            and not node.keywords):
        parts = [_const_eval(a, env, depth + 1) for a in node.args]
        if all(isinstance(x, str) for x in parts):
            return os.path.join(*parts)
    return ("<expr>", ast.unparse(node))


@functools.lru_cache(maxsize=None)
def trainer_constants(rev=None):
    """{name: value} for the trainer at a git revision (None = the working
    tree): every upper-case module constant of TRAINER_SOURCES not in
    NOT_REGIME, as `<file stem>.<NAME>`, and every keyword default of
    `train_mirt.run` not in RUN_NOT_REGIME, as `run.<name>`. None when the
    revision cannot be read — a record whose code cannot be recovered cannot
    be shown to match anything."""
    trees = {}
    for rel in TRAINER_SOURCES:
        text = _source_text(rel, rev)
        if text is None:
            if rev is not None and _source_text(rel, None) is not None:
                continue           # a file the revision predates: its constants read as missing
            return None
        trees[rel] = ast.parse(text)
    # One namespace for name resolution: train_mirt imports most of what it
    # uses from model_constants, and the names do not collide.
    env = {}
    per_file = {}
    for rel, tree in trees.items():
        stem = os.path.splitext(os.path.basename(rel))[0]
        for node in tree.body:
            if isinstance(node, ast.Assign) and len(node.targets) == 1:
                target, value = node.targets[0], node.value
            elif isinstance(node, ast.AnnAssign) and node.value is not None:
                target, value = node.target, node.value
            else:
                continue
            if isinstance(target, ast.Name) and target.id.isupper():
                env.setdefault(target.id, value)
                per_file[(stem, target.id)] = value
    out = {f"{stem}.{name}": _const_eval(v, env)
           for (stem, name), v in per_file.items() if name not in NOT_REGIME}
    tm = trees.get("pipeline/train_mirt.py")
    run_def = next((n for n in tm.body if isinstance(n, ast.FunctionDef)
                    and n.name == "run"), None) if tm is not None else None
    if run_def is None:
        return None
    a = run_def.args
    pos = list(zip(a.args[len(a.args) - len(a.defaults):], a.defaults))
    for arg, default in pos + list(zip(a.kwonlyargs, a.kw_defaults)):
        if default is not None and arg.arg not in RUN_NOT_REGIME:
            out[f"run.{arg.arg}"] = _const_eval(default, env)
    return out


@functools.lru_cache(maxsize=None)
def _bank_paths():
    """The taught bank's two files as the working tree's trainer names them
    (`train_mirt.LABELS`, `train_mirt.MOTIF_PROXIES`), read from its source so
    no caller of this module has to import the trainer and torch with it."""
    tree = ast.parse(_source_text("pipeline/train_mirt.py", None))
    env = {"PROJECT_ROOT": ast.Constant(PROJECT_ROOT)}
    for node in tree.body:
        if (isinstance(node, ast.Assign) and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
                and node.targets[0].id != "PROJECT_ROOT"):
            env.setdefault(node.targets[0].id, node.value)
    paths = {name: _const_eval(env[name], env)
             for name in ("LABELS", "MOTIF_PROXIES")}
    require(all(isinstance(v, str) for v in paths.values()),
            f"cannot resolve the taught bank's paths from the trainer: {paths}")
    return paths


def production_value(knob):
    """What production runs a `train_mirt.run` keyword at: its default in the
    working tree's source."""
    consts = trainer_constants(None)
    require(consts is not None and f"run.{knob}" in consts,
            f"cannot read train_mirt.run's default for {knob!r} from the "
            f"working tree")
    return consts[f"run.{knob}"]


def _same(a, b):
    if isinstance(a, bool) or isinstance(b, bool):
        return (isinstance(a, (bool, int)) and isinstance(b, (bool, int))
                and bool(a) == bool(b))
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return math.isclose(float(a), float(b), rel_tol=1e-9, abs_tol=1e-12)
    if isinstance(a, (tuple, list)) and isinstance(b, (tuple, list)):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    return a == b


def _held_production():
    """{stop unit: (held share, calibrated)} as production arms run them —
    `ablation_mirt.held_out_kwargs`, read from the same source constants."""
    consts = trainer_constants(None)
    require(consts is not None, "cannot read the trainer's source")
    row = (consts["train_mirt.STOP_ROW_FRAC"], consts["train_mirt.CALIBRATE"])
    aside = (consts["ablation_mirt.HELD_ASIDE_FRAC"], False)
    return {"row": row, "problem": aside, "spread": aside}


def baseline_drift(record):
    """[(knob, what the record ran, what production runs)] for every way one
    arm record differs from the production baseline; empty when it matches.
    A value the record does not carry is reported as `<absent>`."""
    absent = "<absent>"
    cfg = record.get("config", {}) or {}
    mt, pins = record.get("metrics", {}), record.get("pins", {})
    drift = []
    for knob in RECORDED_KNOBS:
        if knob in cfg:
            continue
        have = mt.get(knob)
        want = production_value(knob)
        if have is None or not _same(have, want):
            drift.append((knob, absent if have is None else have, want))
    for pin in LAYOUT_PINS:
        if pin in cfg:
            continue
        have, want = pins.get(pin), production_value(pin)
        if have is None or not _same(have, want):
            drift.append((pin, absent if have is None else have, want))
    unit = str(mt.get("stop_unit", cfg.get("stop_unit", "row")))
    want = _held_production().get(unit)
    have = (mt.get("stop_row_frac"), mt.get("calibrated"))
    if want is None or None in have or not (_same(have[0], want[0])
                                            and _same(have[1], want[1])):
        drift.append((f"held aside ({unit})", have, want))
    bank = _bank_paths()
    for pin, path, key in (("labels_sha", bank["LABELS"], "bank_labels"),
                           ("proxies_sha", bank["MOTIF_PROXIES"], "bank_proxies")):
        if key in cfg:
            continue
        want = file_digest(path) if os.path.exists(path) else None
        if pins.get(pin) is None or pins.get(pin) != want:
            drift.append((pin, pins.get(pin, absent), want))
    if pins.get("trainer_dirty"):
        drift.append(("trainer source", "uncommitted edits at run time",
                      "the committed revision"))
    rev = pins.get("git")
    then = trainer_constants(str(rev)) if rev else None
    now = trainer_constants(None)
    if then is None:
        drift.append(("trainer source", f"revision {rev!r} unreadable",
                      "a readable revision"))
    else:
        for name in sorted(set(then) | set(now)):
            a, b = then.get(name, _UNRESOLVED), now.get(name, _UNRESOLVED)
            if a is _UNRESOLVED or b is _UNRESOLVED or not _same(a, b):
                drift.append((name, absent if a is _UNRESOLVED else a,
                              absent if b is _UNRESOLVED else b))
    return drift


def require_production_baseline(records):
    """Refuse any record measured under a baseline other than the production
    one that ships now (see the block comment above). `records` is
    {name: record}; every stale arm is listed at once."""
    stale = {}
    for name, r in records.items():
        d = baseline_drift(r)
        if d:
            stale[name] = d
    if not stale:
        return
    lines = []
    for name, d in sorted(stale.items())[:12]:
        shown = "; ".join(f"{k} {a!r} (production {b!r})" for k, a, b in d[:4])
        more = f"; +{len(d) - 4} more" if len(d) > 4 else ""
        lines.append(f"  {name}: {shown}{more}")
    if len(stale) > 12:
        lines.append(f"  … and {len(stale) - 12} more arms")
    raise AblationError(
        f"{len(stale)} of {len(records)} arm record(s) ran under a baseline "
        f"other than the production one:\n" + "\n".join(lines) +
        "\nThey are stale, not wrong: archive the panel "
        "(`python -m ablations.archive_panel <panel>`) and re-measure it.")


def panel_regime(records, ramp_may_vary=False, mutual_may_vary=False,
                 prior_may_vary=False, rates_may_vary=False,
                 barrier_may_vary=False):
    """The (epoch budget, learning-rate schedule) a panel's arms share, after
    requiring every arm to have run under the production baseline
    (`require_production_baseline`) — and a hard failure if the arms differ on
    the budget, the schedule, the opening ramp, the mutual-orthogonality term
    (weight, detachment), the floor's source, the held share per stop unit, the
    ability prior and base-rate start, the two learning rates or the slope
    barrier, unless the panel is one that SWEEPS that knob and says so. These
    are what a BASELINE CHANGE moves.

    The production check is per arm and exempts a knob the arm's config
    declares; the checks below are across arms, so a panel that declares a
    knob on some arms and not others straddles two values of it, which only a
    panel built to sweep it may do.

    A SMOKE ARM IS REFUSED by the manifest check every producer runs: an arm's
    recorded config must equal its manifest entry, and `run_panel
    --smoke-epochs` writes its override into the config. A budget a manifest
    DECLARES is a deliberate arm — that is what a budget-sweep panel is made
    of — and such a panel reads its arms with its own producer rather than
    through this.
    """
    require_production_baseline(records)
    budgets = {r["metrics"]["epochs"] for r in records.values()}
    require(len(budgets) == 1,
            f"the panel's arms ran at {sorted(budgets)} epochs — a contrast "
            f"between arms stopped at different budgets is a contrast between "
            f"the budgets as much as between the arms")
    schedules = {r["metrics"]["lr_schedule"] for r in records.values()}
    require(len(schedules) == 1,
            f"the panel's arms ran under {sorted(schedules)} schedules — the "
            f"panel straddles a baseline change, and a contrast across it is "
            f"between the schedules as much as between the arms")
    # Every key read below is present: the production check above refuses a
    # record that does not carry it.
    ramps = {int(r["metrics"]["lr_warmup_epochs"]) for r in records.values()}
    require(ramp_may_vary or len(ramps) == 1,
            f"the panel's arms ran opening ramps of {sorted(ramps)} epochs — "
            f"the panel straddles a baseline change")
    # The mutual term as (weight, detached); a weight of zero has no
    # detachment to speak of. `detach` and `axis_space` sweep it by design.
    mutual = set()
    for r in records.values():
        w = float(r["metrics"]["ortho_axes"])
        mutual.add((w, w > 0 and bool(r["metrics"]["ortho_axes_detach"])))
    require(mutual_may_vary or len(mutual) == 1,
            f"the panel's arms ran mutual-orthogonality terms of {sorted(mutual)} "
            f"(weight, detached) — the panel straddles a baseline change")
    floors = {str(r["metrics"]["floor_mode"]) for r in records.values()}
    require(len(floors) == 1,
            f"the panel's arms drew their floors from {sorted(floors)} — the "
            f"panel straddles a baseline change")
    # What is held aside and whether the curve is calibrated on it, per stop
    # unit — a panel may score some arms on held rows and others on held
    # problems, but within a unit one share and one switch.
    held = {}
    for r in records.values():
        mt = r["metrics"]
        unit = str(mt.get("stop_unit", r.get("config", {}).get("stop_unit", "row")))
        held.setdefault(unit, set()).add(
            (round(float(mt["stop_row_frac"]), 6), bool(mt["calibrated"])))
    for unit, vals in sorted(held.items()):
        require(len(vals) == 1,
                f"the panel's {unit}-held arms ran (held share, calibrated) = "
                f"{sorted(vals)} — the panel straddles a baseline change")
    # `prior_start` sweeps the ability prior and the base-rate start by design.
    for knob in ("theta_laplace", "init_base_rate"):
        vals = {bool(r["metrics"][knob]) for r in records.values()}
        require(prior_may_vary or len(vals) == 1,
                f"the panel's arms ran {knob} = {sorted(vals)} — the panel "
                f"straddles a baseline change")
    # `lr` sweeps the two learning rates by design.
    rates = {arm_rates(r) for r in records.values()}
    require(rates_may_vary or len(rates) == 1,
            f"the panel's arms ran (network, field) rates of {sorted(rates)} — "
            f"the panel straddles a baseline change")
    # `barrier` sweeps the slope barrier by design.
    barriers = {float(r["metrics"]["shallow_w"]) for r in records.values()}
    require(barrier_may_vary or len(barriers) == 1,
            f"the panel's arms ran slope-barrier weights of {sorted(barriers)} "
            f"— the panel straddles a baseline change")
    return budgets.pop(), schedules.pop()


def panel_budget(records):
    """The epoch budget a panel's arms share; see `panel_regime`."""
    return panel_regime(records)[0]


@dataclass(frozen=True)
class Figure:
    """One measured number. `fmt` is a display format (see `render`); `note` is a
    one-line statement of what the number IS, kept in the ledger beside it."""
    key: str
    value: float
    fmt: str
    note: str = ""

    def __post_init__(self):
        require(_KEY_RE.match(self.key) is not None, f"bad figure key {self.key!r}")
        require(self.key.rsplit(".", 1)[-1] not in _SUFFIX_LOOKALIKES,
                f"figure key {self.key!r} ends in a file-suffix lookalike")
        require(isinstance(self.value, (int, float)) and not isinstance(self.value, bool),
                f"{self.key}: value must be a number, got {type(self.value).__name__}")
        require(math.isfinite(self.value), f"{self.key}: value is not finite")
        render(self.value, self.fmt)       # a bad format fails at emission, not at sync

    @property
    def text(self):
        return render(self.value, self.fmt)


def render(value, fmt):
    """Display text for a raw value.

    `~N`     round to the nearest N, thousands separator: (220463, "~1000") → "220,000"
    `%SPEC`  value×100 through the Python format SPEC: (0.31, "%.0f") → "31"
    `rank`   an INTERNAL rank scalar as its kyu/dan label: (-24.3, "rank") → "25k"
    SPEC     the Python format spec itself: (0.8534, ".2f") → "0.85"; (22, "d") → "22"
    """
    if fmt == "rank":
        # Pure arithmetic on the one internal scale (0 = the 1k/1d boundary,
        # integers are band edges), so the label is a function of the stored
        # value alone — the curve that produced it is the producer's business.
        from utils.rating.rank_surveys import value_to_rank
        return value_to_rank(value)
    if fmt.startswith("~"):
        step = int(fmt[1:])
        require(step > 0, f"bad rounding step in format {fmt!r}")
        return f"{int(round(value / step)) * step:,d}"
    if fmt.startswith("%"):
        return format(value * 100.0, fmt[1:])
    if fmt == "d":
        require(float(value).is_integer(), f"format 'd' on a non-integer {value!r}")
        return format(int(value), "d")
    return format(value, fmt)


# --- provenance ------------------------------------------------------------------

def snapshot():
    """What the figures were measured against: the commit, the attempt-log frontier
    and the published data version. Every input is required — a ledger entry that
    cannot say what it was measured on is not evidence."""
    git = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=PROJECT_ROOT,
                         capture_output=True, text=True, check=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain"], cwd=PROJECT_ROOT,
                           capture_output=True, text=True, check=True).stdout.strip()
    require(os.path.exists(DB_SQLITE), f"no {DB_SQLITE} — run pipeline.fetch_database")
    con = sqlite3.connect(f"file:{DB_SQLITE}?mode=ro", uri=True)
    try:
        db_max_id = con.execute("SELECT MAX(id) FROM tsumego_reports").fetchone()[0]
    finally:
        con.close()
    require(db_max_id is not None, "tsumego_reports is empty")
    meta_path = os.path.join(PROJECT_ROOT, "pwa", "tsumegos", "embedding_meta.json")
    require(os.path.exists(meta_path), f"no {meta_path} — run pipeline.package_for_pwa")
    with open(meta_path) as f:
        data_version = json.load(f).get("data_version")
    require(isinstance(data_version, str) and data_version, "embedding_meta.json has no data_version")
    return {
        "at": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git": git + ("+dirty" if dirty else ""),
        "db_max_id": int(db_max_id),
        "data_version": data_version,
    }


# --- the ledger ------------------------------------------------------------------

def load_ledger():
    if not os.path.exists(LEDGER_PATH):
        return {"figures": {}}
    with open(LEDGER_PATH) as f:
        ledger = json.load(f)
    require(isinstance(ledger.get("figures"), dict), f"{LEDGER_PATH}: no 'figures' object")
    return ledger


def update_ledger(ledger, figures, producer, tier, measured):
    """Merge one producer's figures into the ledger in place. Keys the producer did
    not emit are untouched, so a cheap tier never clobbers an expensive one's
    figures. Returns [(key, old_text | None, new_text)] for every key that changed."""
    require(tier in TIERS, f"{producer}: unknown tier {tier!r}")
    changes = []
    entries = ledger["figures"]
    seen = set()
    # A key this producer owns but no longer emits is retired: a renamed or dropped
    # figure would otherwise sit in the ledger forever, still backing a span.
    emitted = {f.key for f in figures}
    for key in [k for k, e in entries.items()
                if e.get("producer") == producer and k not in emitted]:
        changes.append((key, entries.pop(key).get("text"), None))
    for fig in figures:
        require(fig.key not in seen, f"{producer} emitted {fig.key} twice")
        seen.add(fig.key)
        old = entries.get(fig.key)
        if old is not None and old.get("producer") != producer:
            raise AblationError(
                f"{fig.key} is owned by {old.get('producer')}, not {producer}")
        entry = {
            "value": fig.value, "fmt": fig.fmt, "text": fig.text,
            "producer": producer, "tier": tier, "note": fig.note,
            "measured": measured,
        }
        if old is None or old.get("text") != entry["text"] or old.get("value") != fig.value:
            changes.append((fig.key, None if old is None else old.get("text"), entry["text"]))
        entries[fig.key] = entry
    return changes


def save_ledger(ledger, ran=()):
    """Write the ledger back, keeping every key this run did not own.

    A run holds the whole ledger in memory from the moment it starts, so a
    straight rewrite would erase whatever another run landed meanwhile — and
    producers are run concurrently as a matter of course, since a cheap one
    reading arm records has no reason to wait behind a GPU measurement. What a
    run OWNS is the keys of the producers it actually executed: those it writes,
    retirements included. Every other key is taken from the file as it stands at
    write time rather than from the copy this run loaded.

    `ran` is the producers executed. Empty means the caller owns everything,
    which is the honest default for a caller that cannot say — it restores the
    old whole-file behaviour rather than silently half-merging."""
    if ran:
        owned = set(ran)
        try:
            with open(LEDGER_PATH, encoding="utf-8") as f:
                on_disk = json.load(f).get("figures", {})
        except (OSError, ValueError):
            on_disk = {}
        merged = dict(ledger["figures"])
        for key, entry in on_disk.items():
            if entry.get("producer") not in owned and key not in merged:
                merged[key] = entry
        # A key this run holds whose producer it did NOT run is stale in memory
        # if the disk copy moved under it: the disk wins, being the later write.
        for key, entry in on_disk.items():
            if entry.get("producer") not in owned:
                merged[key] = entry
        ledger["figures"] = merged
    ledger["_about"] = (
        "Measured figures the documents quote, one key per number. Written by "
        "`python -m ablations`; raw `value` + `fmt` are the record, `text` is "
        "derived. Never edit by hand — re-run the producer.")
    ledger["figures"] = dict(sorted(ledger["figures"].items()))
    with open(LEDGER_PATH, "w") as f:
        json.dump(ledger, f, indent=2, ensure_ascii=False, sort_keys=False)
        f.write("\n")


# --- the documents ---------------------------------------------------------------

def _scan(doc_rel):
    path = os.path.join(PROJECT_ROOT, doc_rel)
    require(os.path.exists(path), f"document {doc_rel} is missing")
    with open(path, encoding="utf-8") as f:
        return path, f.read()


def document_keys(text):
    """Every ledger key a document depends on: the figures it quotes in spans and
    the ones its guards are evaluated against. A guard that does not parse
    contributes nothing here; `check_guards` is what reports it."""
    keys = {m.group(1) for m in SPAN_RE.finditer(text)}
    for m in GUARD_RE.finditer(text):
        g = _GUARD_EXPR_RE.match(m.group(1))
        if g is not None:
            keys.add(g.group("key"))
    return keys


def measured_range(ledger, text, doc_rel):
    """{"earliest": "YYYY-MM-DD", "latest": "YYYY-MM-DD"}: the UTC days bounding
    when the figures `text` depends on were measured, from the ledger's own
    stamps. A key the ledger lacks is skipped — the span and guard checks report
    it — but a ledgered key with no usable stamp fails, because a figure that
    cannot say when it was measured cannot be dated, and a document depending on
    no ledgered figure has no range to state."""
    entries = ledger["figures"]
    days = []
    for key in sorted(document_keys(text)):
        if key not in entries:
            continue
        at = entries[key].get("measured", {}).get("at")
        require(isinstance(at, str) and _AT_RE.match(at) is not None,
                f"{doc_rel}: {key} carries no measured.at stamp in the ledger")
        days.append(at[:10])
    require(days, f"{doc_rel}: depends on no ledgered figure, so it has no measurement dates")
    return {"earliest": min(days), "latest": max(days)}


def sync_documents(ledger, write=True):
    """Rewrite every span's text from the ledger — the figure spans and the
    measured-between dates. Returns [(doc, key, old_text, new_text)] for each
    span that changed, a date span reporting as `measured.earliest` or
    `measured.latest`; a span whose key the ledger does not hold is an error,
    because a key in a document is a claim that a producer backs it."""
    entries = ledger["figures"]
    changes = []
    for doc_rel in DOCUMENTS:
        path, text = _scan(doc_rel)

        def _sub(m):
            key, old = m.group(1), m.group(2)
            require(key in entries, f"{doc_rel}: <span data-fig=\"{key}\"> has no ledger entry")
            new = entries[key]["text"]
            if new != old:
                changes.append((doc_rel, key, old, new))
            return f'<span data-fig="{key}">{new}</span>'

        updated = SPAN_RE.sub(_sub, text)

        if MEASURED_SPAN_RE.search(text) is not None:
            dates = measured_range(ledger, text, doc_rel)

            def _sub_date(m):
                which, old = m.group(1), m.group(2)
                new = dates[which]
                if new != old:
                    changes.append((doc_rel, f"measured.{which}", old, new))
                return f'<span data-fig-measured="{which}">{new}</span>'

            updated = MEASURED_SPAN_RE.sub(_sub_date, updated)

        if write and updated != text:
            with open(path, "w", encoding="utf-8") as f:
                f.write(updated)
    return changes


def check_documents(ledger):
    """Every span in every document carries exactly the ledger's text — the
    figure spans and the measured-between dates. Returns the number of spans
    checked; raises listing every disagreement at once."""
    entries = ledger["figures"]
    problems, n = [], 0
    for doc_rel in DOCUMENTS:
        _, text = _scan(doc_rel)
        for m in SPAN_RE.finditer(text):
            n += 1
            key, shown = m.group(1), m.group(2)
            if key not in entries:
                problem = f"{doc_rel}: {key} has no ledger entry"
            elif entries[key]["text"] != shown:
                problem = f"{doc_rel}: {key} shows {shown!r}, ledger says {entries[key]['text']!r}"
            else:
                continue
            if problem not in problems:       # one line per (document, key), not per language block
                problems.append(problem)
        if MEASURED_SPAN_RE.search(text) is not None:
            dates = measured_range(ledger, text, doc_rel)
            for m in MEASURED_SPAN_RE.finditer(text):
                n += 1
                which, shown = m.group(1), m.group(2)
                if dates[which] != shown:
                    problems.append(f"{doc_rel}: its figures were measured {which} on "
                                    f"{dates[which]}, the document says {shown!r}")
    require(not problems, "documents disagree with the ledger:\n  " + "\n  ".join(problems))
    return n


_OPS = {
    "==": lambda a, b: a == b, "!=": lambda a, b: a != b,
    "<": lambda a, b: a < b, "<=": lambda a, b: a <= b,
    ">": lambda a, b: a > b, ">=": lambda a, b: a >= b,
}


def eval_guard(expr, entries):
    """One guard expression against the ledger's raw values. Returns the failure
    as a string, or None when the guard holds. A malformed expression or an
    unledgered key is itself a failure — a guard nobody can evaluate guards nothing."""
    m = _GUARD_EXPR_RE.match(expr)
    if m is None or (m.group("lop") is None and m.group("rop") is None):
        return f"unparseable guard {expr!r}"
    key = m.group("key")
    if key not in entries:
        return f"guard {expr!r}: {key} has no ledger entry"
    value = entries[key]["value"]
    if m.group("lop") is not None and not _OPS[m.group("lop")](float(m.group("lo")), value):
        return f"guard {expr!r} violated: {key} is {value}"
    if m.group("rop") is not None and not _OPS[m.group("rop")](value, float(m.group("hi"))):
        return f"guard {expr!r} violated: {key} is {value}"
    return None


def check_guards(ledger):
    """Every fig-guard in every document holds against the ledger. Returns the
    number of guards checked; raises listing every violation at once. Evaluation
    reads the LEDGER only — never a producer — so this is as cheap as the span
    check regardless of what tier the guarded figure comes from."""
    entries = ledger["figures"]
    problems, n = [], 0
    for doc_rel in DOCUMENTS:
        _, text = _scan(doc_rel)
        for m in GUARD_RE.finditer(text):
            n += 1
            problem = eval_guard(m.group(1), entries)
            if problem is not None:
                problems.append(f"{doc_rel}: {problem} — rewrite the sentence beside it")
    require(not problems, "document claims disagree with the ledger:\n  " + "\n  ".join(problems))
    return n


def keys_in_documents():
    """{key: [documents quoting it]} — which ledger entries are actually shown."""
    used = {}
    for doc_rel in DOCUMENTS:
        _, text = _scan(doc_rel)
        for m in SPAN_RE.finditer(text):
            used.setdefault(m.group(1), []).append(doc_rel)
    return used
