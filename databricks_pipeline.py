# Code exécuté dans un notebook Databricks (la variable spark y existe déjà).
# Avant : déposer ca1_long.parquet (créé par src/prep.py) dans le volume m5.
import pandas as pd
from pyspark.sql import functions as F

# Dans le notebook : coller d'abord les parties 1 à 3 de bench.py (MODELS, metrics).

# --- 1. Fichier parquet -> table Delta ---------------------------------------
df = spark.read.parquet("/Volumes/workspace/default/m5/ca1_long.parquet")
df.write.mode("overwrite").saveAsTable("workspace.default.ca1_long")

# --- 2. Segmentation ADI / CV², sur le train seulement -----------------------
train = spark.table("workspace.default.ca1_long").filter("split = 'train'")
vente = F.when(F.col("sales") > 0, F.col("sales"))

seg = (train.groupBy("item_id")
    .agg((F.count("*") / F.count(vente)).alias("adi"),
         F.pow(F.stddev_pop(vente) / F.avg(vente), 2).alias("cv2"))
    .withColumn("segment", F.expr("""
        CASE WHEN adi < 1.32 AND cv2 < 0.49 THEN 'smooth'
             WHEN adi < 1.32 THEN 'erratic'
             WHEN cv2 < 0.49 THEN 'intermittent'
             ELSE 'lumpy' END""")))
seg.write.mode("overwrite").saveAsTable("workspace.default.segments_spark")


# --- 3. Benchmark : une fonction Python appliquée à chaque article -----------
def evaluer(g):
    g = g.sort_values("d_num")
    y = g["sales"].to_numpy(dtype=float)
    test = (g["split"] == "test").to_numpy()
    rows = [(g["item_id"].iloc[0], nom, *metrics(y[~test], y[test], f(y[~test])))
            for nom, f in MODELS.items()]
    return pd.DataFrame(rows, columns=["item_id", "model", "mae", "mase", "bias"])


res = (spark.table("workspace.default.ca1_long")
    .select("item_id", "d_num", "sales", "split")
    .groupBy("item_id")
    .applyInPandas(evaluer, "item_id string, model string, mae double, mase double, bias double"))
res.write.mode("overwrite").saveAsTable("workspace.default.benchmark_spark")
