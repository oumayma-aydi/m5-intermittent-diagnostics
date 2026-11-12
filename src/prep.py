import pandas as pd
from pathlib import Path

RAW = Path("data/raw")
OUT = Path("data/processed")
OUT.mkdir(parents=True, exist_ok=True)

STORE = "CA_1"
LAST_TRAIN_DAY = 1913          # d_1914..d_1941 = fenêtre de test (28 jours)

# --- 1. Calendrier ----------------------------------------------------------
cal = pd.read_csv(RAW / "calendar.csv",
                  usecols=["d", "date", "wm_yr_wk", "wday", "month", "year",
                           "event_name_1", "snap_CA"])
cal["d_num"] = cal["d"].str[2:].astype("int16")
cal["date"] = pd.to_datetime(cal["date"])
cal["wm_yr_wk"] = cal["wm_yr_wk"].astype("int32")
cal["snap_CA"] = cal["snap_CA"].astype("int8")
cal["event_name_1"] = cal["event_name_1"].astype("category")
cal = cal.drop(columns="d")

# --- 2. Prix du magasin + premier jour "listé" par article -----------------
prices = pd.read_csv(RAW / "sell_prices.csv")
prices = prices[prices["store_id"] == STORE].drop(columns="store_id")
prices["wm_yr_wk"] = prices["wm_yr_wk"].astype("int32")

first_week = prices.groupby("item_id")["wm_yr_wk"].min()
week_start_d = cal.groupby("wm_yr_wk")["d_num"].min()
first_d = first_week.map(week_start_d).rename("first_d")   # 1er jour de la 1re semaine avec prix

# --- 3. Ventes : filtre magasin, format long -------------------------------
sales = pd.read_csv("data/raw/sales_train_evaluation.csv")
sales = sales[sales["store_id"] == STORE].reset_index(drop=True)
print("wide shape:", sales.shape)                  # attendu (3049, 1947)

id_cols = ["item_id", "dept_id", "cat_id", "store_id"]
day_cols = [c for c in sales.columns if c.startswith("d_")]
long = sales.melt(id_vars=id_cols, value_vars=day_cols,
                  var_name="d", value_name="sales")
del sales
long["d_num"] = long["d"].str[2:].astype("int16")
long["sales"] = long["sales"].astype("int16")
long = long.drop(columns="d")

# --- 4. Vérifications AVANT trim -------------------------------------------
long["first_d"] = long["item_id"].map(first_d)

n_no_price = long.loc[long["first_d"].isna(), "item_id"].nunique()
before = ((long["sales"] > 0) & (long["d_num"] < long["first_d"])).sum()
print("items sans aucun prix:", n_no_price)
print("ventes > 0 avant le premier prix:", before)
print("part de zéros avant trim: %.3f" % (long["sales"] == 0).mean())

# --- 5. Trim des zéros "pas encore listé" ----------------------------------
long = long[long["d_num"] >= long["first_d"]].copy()
long["first_d"] = long["first_d"].astype("int16")
print("part de zéros après trim:  %.3f" % (long["sales"] == 0).mean())

# --- 6. Jointures calendrier + prix ----------------------------------------
long = long.merge(cal, on="d_num", how="left")
long = long.merge(prices, on=["item_id", "wm_yr_wk"], how="left")
print("part de lignes sans prix après trim: %.3f" % long["sell_price"].isna().mean())

# --- 7. Split train / test ---------------------------------------------------
long["split"] = (long["d_num"] > LAST_TRAIN_DAY).map({True: "test", False: "train"})

for c in id_cols + ["split"]:
    long[c] = long[c].astype("category")

# --- 8. Couverture -----------------------------------------------------------
n_items = long["item_id"].nunique()
train_items = long.loc[long["split"] == "train", "item_id"].nunique()
print("articles gardés:", n_items, "| avec historique train:", train_items)

lengths = (long[long["split"] == "train"]
           .groupby("item_id", observed=True).size())
print(lengths.describe())

long.to_parquet(OUT / "ca1_long.parquet", index=False)
print("sauvegardé:", OUT / "ca1_long.parquet", long.shape)