import numpy as np
import pandas as pd
from bench import DATA, RESULTS, H, SEASON, croston, tsb

RATIO = 2       # alerte si on prévoit plus du double, ou moins de la moitié
FAULTS = ["nulle", "arret", "biais"]


# --- 1. Les 3 règles : on renvoie la première qui se déclenche ---------------
def diagnose(train, test, pred):
    recent = train[-H:].sum()                 # ventes des 28 derniers jours connus
    if pred.sum() == 0 and recent > 0:
        return "nulle"                        # on prévoit 0, mais ça se vendait
    if recent == 0 and pred.sum() >= 1:
        return "arret"                        # plus de ventes, mais on prévoit encore
    ratio = pred.sum() / max(test.sum(), 1)   # prévu / réel (max évite de diviser par 0)
    if ratio > RATIO or ratio < 1 / RATIO:
        return "biais"                        # beaucoup trop, ou beaucoup trop peu
    return "ok"


# --- 2. Injection : on casse exprès, pour savoir où est la faute -------------
def inject(fault, train, test):
    train, test = train.copy(), test.copy()   # ne jamais modifier l'original
    if fault == "arret":                      # le produit ne se vend plus
        train[-H:] = 0
        test[:] = 0
    pred = croston(train)
    if fault == "nulle":
        pred = pred * 0
    if fault == "biais":
        pred = pred * 3
    return train, test, pred


# --- 3. Précision et rappel de chaque règle ----------------------------------
def scores(truth, found):
    rows = []
    for f in FAULTS:
        hits = ((truth == f) & (found == f)).sum()
        rows.append((f, hits, (found == f).sum(), (truth == f).sum(),
                     hits / max((found == f).sum(), 1),    # précision
                     hits / max((truth == f).sum(), 1)))   # rappel
    return pd.DataFrame(rows, columns=["regle", "bonnes_alertes", "alertes",
                                       "fautes", "precision", "rappel"]).round(3)


# --- 4. Programme principal --------------------------------------------------
def main():
    df = pd.read_parquet(DATA / "ca1_long.parquet",
                         columns=["item_id", "d_num", "sales", "split"])
    df = df.sort_values(["item_id", "d_num"])
    rng = np.random.default_rng(42)           # hasard fixe : résultat reproductible

    rows = []
    for item, g in df.groupby("item_id", observed=True):
        y = g["sales"].to_numpy(dtype=float)
        is_test = (g["split"] == "test").to_numpy()
        train, test = y[~is_test], y[is_test]
        if len(train) <= SEASON or train.sum() == 0:
            continue
        truth = rng.choice(["ok"] + FAULTS)   # 1 article = 1 faute, ou aucune
        rows.append((item, truth, diagnose(*inject(truth, train, test)),
                     diagnose(train, test, croston(train)),
                     diagnose(train, test, tsb(train))))

    res = pd.DataFrame(rows, columns=["item_id", "faute", "trouve",
                                      "croston_reel", "tsb_reel"])
    table = scores(res["faute"], res["trouve"])
    RESULTS.mkdir(exist_ok=True)
    table.to_csv(RESULTS / "diagnostic_scores.csv", index=False)

    print("Faute injectée (lignes) et diagnostic trouvé (colonnes) :")
    print(pd.crosstab(res["faute"], res["trouve"]).to_string(), "\n")
    print(table.to_string(index=False), "\n")
    print("Diagnostic des vraies prévisions, sans injection :")
    print(res[["croston_reel", "tsb_reel"]].apply(lambda c: c.value_counts())
          .fillna(0).astype(int).to_string())


if __name__ == "__main__":
    main()
