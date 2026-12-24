import pandas as pd
from statsforecast.models import CrostonClassic, CrostonSBA, TSB
from bench import DATA, H, ALPHA, croston, sba, tsb

# Pour chaque méthode : (ma fonction, celle de statsforecast)
PAIRS = {"croston": (croston, CrostonClassic()),
         "sba": (sba, CrostonSBA()),
         "tsb": (tsb, TSB(alpha_d=ALPHA, alpha_p=ALPHA))}

df = pd.read_parquet(DATA / "ca1_long.parquet",
                     columns=["item_id", "d_num", "sales", "split"])
df = df[df["split"] == "train"].sort_values(["item_id", "d_num"])

rows = []
for item, g in df.groupby("item_id", observed=True):
    y = g["sales"].to_numpy(dtype=float)
    if y.sum() == 0:                               # aucune vente : rien à comparer
        continue
    for name, (mine, theirs) in PAIRS.items():
        a = mine(y)[0]                             # ma prévision
        b = theirs.forecast(y=y, h=H)["mean"][0]   # celle de statsforecast
        rows.append((name, abs(a - b)))

res = pd.DataFrame(rows, columns=["modele", "ecart"])
print(res.groupby("modele")["ecart"].agg(["count", "mean", "max"]).round(4))
