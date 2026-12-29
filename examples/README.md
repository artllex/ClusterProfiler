# Cluster Profiler

Which features make one cluster different from the rest of the population? Cluster Profiler groups mixed tabular data and builds a short profile for each group. You can apply the fitted model to new rows without refitting it.

## Try it

Tested with Python 3.11. From the repository directory, run

```bash
python -m pip install -r requirements.txt
python example.py
python -m pytest -q
```

For both optional UMAP variants, install `requirements-umap.txt` instead. Their tests skip when UMAP is absent.

```python
from cluster_profiler import ClusterProfiler
from example import sample

df = sample()
model = ClusterProfiler(["sessions", "minutes"], ["device"], k_range=range(2, 6))
rows = model.fit_transform(df)
_, profiles = model.summarize_to_table(rows, model.num_features, model.cat_features)
print(profiles[["cluster", "n", "summary"]])
```

The example generates 240 synthetic rows in three deliberately separated groups. KMeans recovers three groups of 80, with a silhouette score of 0.876 for k = 3. One profile has 60 sessions and 32 minutes on average. All its rows are desktop sessions, three times the overall desktop share. This example checks the mechanics of profiling. It does not measure real-world segmentation quality.

## How it works

The model imputes and scales numeric features and one-hot encodes categories. It fits KMeans in the chosen representation, selecting k by silhouette score on up to 20,000 rows. Inspect `silhouette_scores_` to compare candidates.

| Method | Representation |
| --- | --- |
| `baseline` | All preprocessed features |
| `pca` | Principal components retaining the requested share of variance |
| `rf` | Features ranked by a random forest classifier |
| `umap` | UMAP embedding |
| `rf_umap` | UMAP applied to the features selected by the forest |

The RF variants use a binary training label supplied as `y_col`. Keep that column out of the features, use complete labels and evaluate on separate data. The label guides feature selection, so separation on that same label is not independent validation. The 2D chart is a projection. Use the fitted representation's scores to compare k.

## Reading a profile

- Numeric differences use Cohen's d against the full sample, which includes the cluster. Treat these differences as descriptive.
- Categorical lift divides a group's share by the overall share. Mean KL divergence measures how far its category distributions depart from the overall distributions.
- `distinctiveness_score` adds the mean absolute numeric effect passing the threshold to mean categorical KL divergence. This is a ranking heuristic within one analysis. Compare groups using the same features and thresholds.
- `agg_spec` and `computed` allow custom aggregates and derived columns.

This standalone edition makes UMAP optional, records silhouette scores, handles one-dimensional projections and replaces a domain-specific example with synthetic data.
