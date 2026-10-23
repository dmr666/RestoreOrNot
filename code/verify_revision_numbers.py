# -*- coding: utf-8 -*-
"""Verify that every number the revised manuscript claims is reproducible from the CSVs.

Each check states the claim as it appears in main.tex, recomputes it from out/*.csv,
and prints PASS/FAIL with the tolerance used. Exit code = number of failures.
"""
from __future__ import annotations

import csv
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import local_common as LC

fails = []


def check(name: str, claim: float, actual: float, tol: float = 0.0006) -> None:
    ok = abs(claim - actual) <= tol
    print(f"{'PASS' if ok else 'FAIL'}  {name:38s} claim={claim:<10.4f} csv={actual:<10.4f} tol={tol}")
    if not ok:
        fails.append(name)


def find(name: str) -> Path:
    """先在 results/raw 找,再退回 results/tables(随包发布的表放在后者)。"""
    for d in (LC.OUT, getattr(LC, "TABLES", LC.OUT / ".." / "tables")):
        p = Path(d) / name
        if p.exists():
            return p
    return LC.OUT / name


def load(name: str, tag: str | None = None) -> dict:
    p = find(name)
    out = {}
    for r in csv.DictReader(open(p, encoding="utf-8")):
        if tag and r.get("tag") != tag:
            continue
        if not r.get("mAP50") or not r.get("family"):
            continue
        try:
            seed = int(r.get("seed") or 42)
            out[(r["dataset"], r["family"], int(r["level"]), r["arm"], seed)] = float(r["mAP50"])
        except (ValueError, KeyError):
            continue
    return out


fin = load("results_rd_final.csv")
ext = load("results_rd_ext.csv")
choice = {}
for r in csv.DictReader(open(LC.OUT / "oracle_choice.csv", encoding="utf-8")):
    choice[(r["dataset"], r["family"], int(r["level"]))] = float(r["oracle"])

# --- the four numbers of the regression story (GC10 defocus L2, seed 42)
key = ("gc10", "defocus", 2)
check("defocus L2 no-restoration", 0.4407, fin[(key[0], key[1], key[2], "identity", 42)])
check("defocus L2 oracle old (unregistered)", 0.3108, fin[(key[0], key[1], key[2], "oracle_deblur", 42)])
check("defocus L2 oracle registered 1e-3", 0.5231, ext[(key[0], key[1], key[2], "oracle_deblur_fix", 42)])
check("defocus L2 oracle best 1e-2", 0.5746, ext[(key[0], key[1], key[2], "oracle_wiener_1e-2", 42)])
check("registration penalty 0.212", 0.2123, ext[(key[0], key[1], key[2], "oracle_deblur_fix", 42)]
      - fin[(key[0], key[1], key[2], "oracle_deblur", 42)])

# --- recovered fractions quoted in the abstract and Section 4.3
frac_claim = {
    ("gc10", "defocus", 1): 115, ("gc10", "defocus", 2): 73, ("gc10", "defocus", 3): 32,
    ("gc10", "motion", 1): 90, ("gc10", "motion", 2): 69, ("gc10", "motion", 3): 36,
    ("neu", "defocus", 1): 108, ("neu", "defocus", 2): 97, ("neu", "defocus", 3): 88,
    ("neu", "motion", 1): 86, ("neu", "motion", 2): 87, ("neu", "motion", 3): 71,
    ("gc10", "lowlight_noise", 1): -22, ("gc10", "lowlight_noise", 2): -3,
    ("gc10", "lowlight_noise", 3): -34, ("neu", "lowlight_noise", 1): 24,
    ("neu", "lowlight_noise", 2): 6, ("neu", "lowlight_noise", 3): -4,
}
for k, v in frac_claim.items():
    none = fin[(k[0], k[1], k[2], "identity", 42)]
    clean = fin[(k[0], "clean", 0, "identity", 42)]
    frac = (choice[k] - none) / (clean - none) * 100.0
    check(f"recovered {k[0]} {k[1]} L{k[2]} (%)", float(v), frac, tol=0.6)

# --- five-seed statistics quoted in Section 4.6 and Table 8
stats = {}
for line in find("stats_multiseed_ext.md").read_text(encoding="utf-8").splitlines():
    if line.startswith("|") and not line.startswith("| dataset") and "---" not in line:
        p = [x.strip() for x in line.strip("|").split("|")]
        if len(p) == 8:
            stats[(p[0], p[1].split()[0], p[1].split()[1], p[2])] = float(p[3])
check("5-seed GC10 defocus L2 oracle", 0.1326, stats[("gc10", "defocus", "L2", "oracle_wiener_1e-2")])
check("5-seed NEU defocus L1 oracle", 0.1614, stats[("neu", "defocus", "L1", "oracle_wiener_1e-2")])
check("5-seed NEU defocus L1 unsharp", 0.0738, stats[("neu", "defocus", "L1", "unsharp")])
check("5-seed GC10 defocus L2 clahe", -0.0395, stats[("gc10", "defocus", "L2", "clahe")])
check("5-seed NEU clean edsr", -0.5181, stats[("neu", "clean", "L0", "edsr")])
check("5-seed GC10 haze L2 clahe", 0.1986, stats[("gc10", "haze", "L2", "clahe")])

# --- verdict counts and the threshold band
def counts(deltas, th):
    return (sum(1 for d in deltas if d < -th), sum(1 for d in deltas if d > th),
            sum(1 for d in deltas if abs(d) <= th))


base = {(d, f, l): v for (d, f, l, a, s), v in fin.items() if a == "identity" and s == 42}
cla = [v - base[(d, f, l)] for (d, f, l, a, s), v in fin.items()
       if a in {"brighten", "bilateral", "unsharp", "clahe", "dehaze_dcp"} and s == 42]
for th, exp in ((0.005, 88), (0.029, 79), (0.086, 66)):
    check(f"classical harmful @ {th}", float(exp), float(counts(cla, th)[0]), tol=0)
orc = [(choice[k] - base[k]) for k in choice]
for th, exp in ((0.005, 4), (0.029, 1), (0.086, 1)):
    check(f"oracle harmful @ {th}", float(exp), float(counts(orc, th)[0]), tol=0)

# --- latency figures
cost = {}
for r in csv.DictReader(open(LC.OUT / "cost_bench.csv", encoding="utf-8")):
    if r["device"] == "cpu-server":
        cost.setdefault(r["arm"], []).append(float(r["ms_median"]))
check("CLAHE CPU ms (server)", 7.3, statistics.median(cost["clahe"]), tol=0.05)
check("DCP CPU ms (server)", 437.4, statistics.median(cost["dehaze_dcp"]), tol=0.05)
dets = [float(r["det_ms_infer"]) for r in csv.DictReader(open(LC.OUT / "results_rd_final.csv", encoding="utf-8"))
        if r.get("det_ms_infer")]
check("detector median ms", 100.6, statistics.median(dets), tol=0.05)
loc = {}
for r in csv.DictReader(open(LC.OUT / "cost_bench_classical_local.csv", encoding="utf-8")):
    loc[r["arm"]] = float(r["ms_median"])
ratio = statistics.median([loc[a] / statistics.median(cost[a])
                           for a in ("clahe", "bilateral", "unsharp", "brighten")])
print(f"INFO  machine ratio local/server = {ratio:.3f} (caption says 1.68)")
for arm, claim in (("oracle_deblur_fix", 57), ("oracle_haze", 24), ("oracle_brighten", 29),
                   ("oracle_rl_10", 1089)):
    check(f"{arm} server-equiv ms", float(claim), loc[arm] / ratio, tol=1.5)

# --- learned-arm dispersion
reps = {r["arm"]: r for r in csv.DictReader(
    open(LC.OUT / "cost_bench_learned_reps.csv", encoding="utf-8"))}
spreads = [float(r["rel_spread_pct"]) for r in reps.values()]
print(f"INFO  learned 5-rep spread: {min(spreads):.2f}-{max(spreads):.2f}% "
      f"(caption says 2.6-3.8%)")
ok_band = abs(min(spreads) - 2.6) < 0.15 and abs(max(spreads) - 3.8) < 0.15
print(f"{'PASS' if ok_band else 'FAIL'}  learned spread band 2.6-3.8%")
if not ok_band:
    fails.append("learned spread band")

print(f"\n{len(fails)} failure(s)")
sys.exit(len(fails))
