from pathlib import Path
import numpy as np
import pandas as pd

DATA = Path("data/processed")
RESULTS = Path("results")
H = 28          # horizon : nombre de jours à prévoir
SEASON = 7      # saison : une semaine
ALPHA = 0.1     # vitesse de mise à jour, fixée à l'avance (pas optimisée)


# --- 1. Segmentation ---------------------------------------------------------
def adi_cv2(y):
    sizes = y[y > 0]                          # quantités des jours avec vente
    adi = len(y) / len(sizes)                 # 1 vente tous les "adi" jours
    cv2 = (sizes.std() / sizes.mean()) ** 2   # variabilité des quantités
    return adi, cv2


def segment(adi, cv2):
    if adi < 1.32:
        return "smooth" if cv2 < 0.49 else "erratic"
    return "intermittent" if cv2 < 0.49 else "lumpy"


# --- 2. Modèles : chacun renvoie H prévisions --------------------------------
def zero(y):
    return np.zeros(H)


def seasonal_naive(y):
    return np.tile(y[-SEASON:], H // SEASON)  # dernière semaine, répétée 4 fois


def moving_average(y):
    return np.full(H, y[-H:].mean())          # moyenne des 28 derniers jours


def croston(y):
    first = int(np.argmax(y > 0))             # position de la première vente
    size, interval, gap = float(y[first]), first + 1.0, 1
    for v in y[first + 1:].tolist():
        if v > 0:                             # mise à jour seulement si vente
            size += ALPHA * (v - size)
            interval += ALPHA * (gap - interval)
            gap = 1
        else:
            gap += 1
    return np.full(H, size / interval)


def sba(y):
    return croston(y) * (1 - ALPHA / 2)       # corrige la surestimation de Croston


def tsb(y):
    first = int(np.argmax(y > 0))
    size, proba = float(y[first]), 1 / (first + 1)
    for v in y[first + 1:].tolist():
        proba += ALPHA * ((v > 0) - proba)    # mise à jour TOUS les jours
        if v > 0:
            size += ALPHA * (v - size)
    return np.full(H, size * proba)


MODELS = {"zero": zero, "seasonal_naive": seasonal_naive,
          "moving_average": moving_average, "croston": croston, "sba": sba, "tsb": tsb}


# --- 3. Métriques ------------------------------------------------------------
def metrics(train, test, pred):
    mae = np.abs(test - pred).mean()
    scale = np.abs(train[SEASON:] - train[:-SEASON]).mean()  # erreur naïve sur le train
    mase = mae / scale if scale > 0 else np.nan
    bias = (pred - test).mean()               # > 0 : on prévoit trop
    return mae, mase, bias


# --- 4. Programme principal --------------------------------------------------
def main():
    RESULTS.mkdir(exist_ok=True)
    df = pd.read_parquet(DATA / "ca1_long.parquet",
                         columns=["item_id", "d_num", "sales", "split"])
    df = df.sort_values(["item_id", "d_num"])

    segments, rows, skipped = [], [], 0
    for item, g in df.groupby("item_id", observed=True):
        y = g["sales"].to_numpy(dtype=float)
        is_test = (g["split"] == "test").to_numpy()
        train, test = y[~is_test], y[is_test]
        if len(train) <= SEASON or train.sum() == 0:   # rien à apprendre
            skipped += 1
            continue
        adi, cv2 = adi_cv2(train)             # train seulement : pas de fuite
        seg = segment(adi, cv2)
        segments.append((item, adi, cv2, seg))
        for name, model in MODELS.items():
            rows.append((item, seg, name, *metrics(train, test, model(train))))

    seg_df = pd.DataFrame(segments, columns=["item_id", "adi", "cv2", "segment"])
    res = pd.DataFrame(rows, columns=["item_id", "segment", "model",
                                      "mae", "mase", "bias"])
    summary = (res.groupby(["segment", "model"])
                  .agg(n_items=("item_id", "size"), mae=("mae", "mean"),
                       mase=("mase", "mean"), bias=("bias", "mean"))
                  .round(3).reset_index())

    seg_df.to_parquet(DATA / "segments.parquet", index=False)
    res.to_parquet(DATA / "metrics_item.parquet", index=False)
    summary.to_csv(RESULTS / "metrics_segment.csv", index=False)

    print("articles évalués:", len(seg_df), "| ignorés:", skipped,
          "| MASE non calculables:", res["mase"].isna().sum())
    print(seg_df["segment"].value_counts().to_string(), "\n")
    print(summary.to_string(index=False))
    print("\nTous segments confondus :")
    print(res.groupby("model")[["mae", "mase", "bias"]].mean().round(3).to_string())


if __name__ == "__main__":
    main()
