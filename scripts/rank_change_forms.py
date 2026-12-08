"""How often do the two forms of the rank-change explanation differ? (Sec. 6.7, "Worked Cases")

Reads the 24 demo users in web/public/data/cases and uses the project's own code in src/steering.py.
For each demo user, ranker and target set it solves the targets, then compares, for every place in the
steered top 10, the stage log (fixed order) with the Shapley split (all orders).

Run from the repository folder:  python3 -B scripts/rank_change_forms.py
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import steering as S  # noqa: E402

CASES = sorted((ROOT / "web" / "public" / "data" / "cases").glob("demo_*.json"))
RANKERS = ("lr", "lgbm", "lmr")
STEP = {"w_h": "model", "alpha": "distance", "beta": "popularity", "lam": "diversity"}
# The two sets with three targets in src/19_export_cases.py (SOLVER_TARGETS), fixed before this analysis.
TARGETS = {
    "mild (2.5 km, 50th pct, 6 groups)": {"km": 2.5, "popularity": 0.5, "cuisines": 6},
    "strong (0.6 km, 20th pct, 9 groups)": {"km": 0.6, "popularity": 0.2, "cuisines": 9},
}


def compare(case, model, targets):
    theta = S.solve_targets(case, model, targets)["theta"]
    active = [k for k in ("alpha", "beta", "lam") if theta[k] > 0]
    log, shap = S.stage_log(case, theta, model), S.shapley_controls(case, theta, model)
    rows = []
    for i in np.where(log["after"] <= 10)[0]:
        a = np.array([-float(log["steps"][STEP[k]][i]) for k in S.CONTROLS])   # positive = up
        b = np.array([-float(shap["phi"][k][i]) for k in S.CONTROLS])
        assert abs(a.sum() - b.sum()) < 1e-9                                  # both sum to the same rank change
        rows.append((np.abs(a - b).max(), a, b))
    return active, rows


def top_controls(v):
    """Controls with the largest absolute share (several if they tie)."""
    m = np.abs(v)
    return set(np.where(m >= m.max() - 1e-9)[0].tolist())


def main():
    cases = [json.loads(p.read_text()) for p in CASES]
    assert len(cases) == 24
    for name, tg in TARGETS.items():
        lists = places = half = one = lead = moved = 0
        gaps = []
        skipped = 0
        for c in cases:
            for m in RANKERS:
                active, rows = compare(c, m, tg)
                if len(active) < 2:
                    skipped += 1
                    continue
                lists += 1
                for gap, a, b in rows:
                    places += 1
                    gaps.append(gap)
                    half += gap >= 0.5 - 1e-9
                    one += gap >= 1 - 1e-9
                    if np.abs(a).max() > 0 or np.abs(b).max() > 0:
                        moved += 1
                        lead += int(not (top_controls(a) & top_controls(b)))   # ties count as agreement
        print(f"{name}: {lists} lists with at least two active controls ({skipped} of {len(cases) * len(RANKERS)} skipped), "
              f"{places} places in the top 10")
        print(f"  shares differ by at least half a place: {half} ({half / places:.1%}); by at least one place: {one} ({one / places:.1%})")
        print(f"  largest difference per place: median {np.median(gaps):.2f}, mean {np.mean(gaps):.2f}, 90th pct {np.percentile(gaps, 90):.2f}, max {max(gaps):.1f}")
        print(f"  control with the largest share differs: {lead} of {moved} places with a non-zero share ({lead / moved:.1%})")


if __name__ == "__main__":
    main()
