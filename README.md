# Prévision de la demande intermittente et diagnostic des prévisions (M5)

Projet en cours. Il compare des méthodes simples pour prévoir les ventes de produits qui se vendent rarement, puis signale automatiquement les prévisions suspectes.

## Données

[M5 Forecasting (Walmart)](https://www.kaggle.com/competitions/m5-forecasting-accuracy), magasin CA_1 : 3 049 articles, 4 788 267 lignes (un article, un jour).

- Les zéros avant le premier prix d'un article sont retirés : il n'était pas encore en vente.
- Test : les 28 derniers jours. Train : tout ce qui précède.
- Les données ne sont pas dans ce dépôt.

## Méthode

1. **Segmentation** avec l'ADI (délai moyen entre deux ventes) et le CV² (variabilité des quantités), calculés sur le train seulement.
2. **Benchmark** de 6 méthodes : prévision nulle, seasonal naive, moyenne mobile, Croston, SBA, TSB. Croston, SBA et TSB sont codés sans bibliothèque de prévision.
3. **Mesures** : MAE, MASE et biais, par segment.
4. **Diagnostic** : 3 règles (prévision nulle, produit arrêté, biais), évaluées en injectant des fautes connues.

## Résultats

Segments : 72 % intermittent, 18 % lumpy, 8 % smooth, 3 % erratic (arrondis).

| Méthode | MAE moyenne |
|---|---|
| TSB | 1,168 |
| Moyenne mobile (28 jours) | 1,174 |
| SBA | 1,192 |
| Croston | 1,209 |
| Seasonal naive | 1,363 |
| Prévision nulle | 1,570 |

- TSB et la moyenne mobile sont presque à égalité.
- Sur le segment intermittent, la prévision nulle a la meilleure MASE (0,952), mais son biais est de -100 % : elle ne prévoit jamais aucune vente. Une seule mesure ne suffit donc pas.

| Règle de diagnostic | Précision | Rappel |
|---|---|---|
| Prévision nulle | 1,00 | 0,94 |
| Produit arrêté | 0,88 | 1,00 |
| Biais | 0,78 | 0,77 |

Détail par segment : `results/metrics_segment.csv`.

## Lancer le projet

Python 3.13. Placer `calendar.csv`, `sell_prices.csv` et `sales_train_evaluation.csv` dans `data/raw/`, puis, depuis la racine :

```
pip install numpy pandas pyarrow pytest
python src/prep.py
python bench.py
python diagnostic.py
python -m pytest -q
```

Les tests utilisent de petites données inventées. GitHub Actions les lance à chaque envoi de code.

## Limites

- Une seule période de test de 28 jours et un seul magasin.
- Le paramètre de lissage (alpha = 0,1) est fixé, pas optimisé.
- Les fautes injectées sont artificielles : de vraies erreurs peuvent être plus difficiles à détecter.

## Avancement

- **Fait** : préparation, segmentation, benchmark, diagnostic, tests et CI, en local avec pandas.
- **Commencé** : Databricks (une table Delta et une agrégation PySpark vérifiée avec pandas).
- **Prévu** : comparaison avec statsforecast, puis migration du pipeline sur Databricks.
