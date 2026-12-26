"""Step 1. Choose the two smoothness settings on practice outbreaks 0-199 only. They are then the defaults of moving_mirror()."""
from pathlib import Path
import pandas as pd
from experiments import rmse, run_simulations

if __name__ == "__main__":
    grid = [dict(sd_change=c, sd_day=d) for c, d in ((.003, .15), (.003, .4), (.01, .15), (.01, .4), (.03, .15), (.03, .4), (.03, .7), (.06, .4), (.06, .7), (.1, .4), (.1, .7))]
    D = run_simulations(range(200), grid)
    rows = [dict(**s, rmse=rmse(D[f"new{i}"] - D.linked14), coverage=((D[f"new{i}"] - D.linked14).abs() < 1.96 * D[f"new{i}_se"]).mean()) for i, s in enumerate(grid)]
    out = pd.DataFrame(rows)
    out.round(5).to_csv(Path(__file__).resolve().parent.parent / "results" / "tuning.csv", index=False)
    print(out.round(4).to_string(index=False))
    print("chosen:", out.loc[out.rmse.idxmin(), ["sd_change", "sd_day"]].to_dict())
