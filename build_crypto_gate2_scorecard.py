#!/usr/bin/env python3
import sys
from pathlib import Path
import pandas as pd

if len(sys.argv) < 2:
    raise SystemExit("Usage: build_crypto_gate2_scorecard.py <crypto_profile_summary.csv> [prod_profile]")

summary_path = Path(sys.argv[1])
prod_profile = sys.argv[2].upper() if len(sys.argv) > 2 else "B"

df = pd.read_csv(summary_path)
df["profile"] = df["profile"].astype(str).str.upper()

# Normalize direction: higher is better except max drawdown magnitude.
df["drawdown_score"] = -df["max_drawdown_pct"]  # less negative is better

rank_cols = {
    "final_equity": False,
    "net_return_pct": False,
    "cagr_pct": False,
    "profit_factor": False,
    "win_rate_pct": False,
    "drawdown_score": False,
    "trades": True,  # fewer trades slightly better
}

score = pd.Series(0.0, index=df.index)
for col, ascending in rank_cols.items():
    if col in df.columns:
        rank = df[col].rank(ascending=ascending, method="min")
        # Convert rank to points: best gets N, worst gets 1.
        score += (len(df) + 1 - rank)

df["gate2_score"] = score
df["gate2_rank"] = df["gate2_score"].rank(ascending=False, method="min").astype(int)

winner = df.sort_values(["gate2_rank", "final_equity"], ascending=[True, False]).iloc[0]["profile"]
prod = df[df["profile"] == prod_profile]

if prod.empty:
    raise SystemExit(f"PROD profile {prod_profile} not found in tournament summary")

prod_row = prod.iloc[0]
winner_row = df[df["profile"] == winner].iloc[0]

gate2 = {
    "prod_profile": prod_profile,
    "research_winner": winner,
    "passed": prod_profile == winner,
    "prod_final_equity": float(prod_row["final_equity"]),
    "winner_final_equity": float(winner_row["final_equity"]),
    "prod_cagr_pct": float(prod_row["cagr_pct"]),
    "winner_cagr_pct": float(winner_row["cagr_pct"]),
    "prod_max_drawdown_pct": float(prod_row["max_drawdown_pct"]),
    "winner_max_drawdown_pct": float(winner_row["max_drawdown_pct"]),
    "equity_gap": float(winner_row["final_equity"] - prod_row["final_equity"]),
    "cagr_gap_pct_points": float(winner_row["cagr_pct"] - prod_row["cagr_pct"]),
    "drawdown_gap_pct_points": float(winner_row["max_drawdown_pct"] - prod_row["max_drawdown_pct"]),
}

outdir = summary_path.parent
scorecard = df.sort_values(["gate2_rank", "profile"])
scorecard.to_csv(outdir / "crypto_gate2_profile_scorecard.csv", index=False)
pd.DataFrame([gate2]).to_csv(outdir / "crypto_gate2_prod_vs_research.csv", index=False)

html = f"""
<html>
<head>
<title>Crypto Gate 2 Scorecard</title>
<style>
body {{ font-family: Arial, sans-serif; margin: 24px; }}
table {{ border-collapse: collapse; margin: 16px 0; }}
th, td {{ border: 1px solid #ddd; padding: 6px 10px; }}
th {{ background: #f4f4f4; }}
.pass {{ color: green; font-weight: bold; }}
.fail {{ color: red; font-weight: bold; }}
</style>
</head>
<body>
<h1>Crypto Gate 2 — Research Winner vs PROD Config</h1>
<p class="{ 'pass' if gate2['passed'] else 'fail' }">
Gate 2 passed: {gate2['passed']}
</p>
<ul>
<li>Current PROD profile: <b>{prod_profile}</b></li>
<li>Research winner: <b>{winner}</b></li>
<li>Equity gap: <b>${gate2['equity_gap']:,.2f}</b></li>
<li>CAGR gap: <b>{gate2['cagr_gap_pct_points']:.2f} percentage points</b></li>
<li>Drawdown gap: <b>{gate2['drawdown_gap_pct_points']:.2f} percentage points</b></li>
</ul>
<h2>Profile Scorecard</h2>
{scorecard.to_html(index=False)}
</body>
</html>
"""
(outdir / "crypto_gate2_scorecard.html").write_text(html)

print("Gate 2 result")
print(pd.DataFrame([gate2]).to_string(index=False))
print()
print("Profile scorecard")
print(scorecard.to_string(index=False))
print()
print(f"Wrote: {outdir / 'crypto_gate2_prod_vs_research.csv'}")
print(f"Wrote: {outdir / 'crypto_gate2_profile_scorecard.csv'}")
print(f"Wrote: {outdir / 'crypto_gate2_scorecard.html'}")
