import numpy as np
import pytest
from cluster_profiler import ClusterProfiler
from example import sample


@pytest.mark.parametrize("method", ["baseline", "pca", "rf", "umap", "rf_umap"])
def test_train_and_predict(method):
    if "umap" in method:
        pytest.importorskip("umap")
    data = sample()
    data["target"] = (data.minutes > 16).astype(int)
    model = ClusterProfiler(["sessions", "minutes"], ["device"], k_range=[2, 3])
    train = data.drop(index=data.index[::5])
    test = data.iloc[::5].drop(columns="target").copy()
    test.loc[0, "device"] = "unknown"
    test.loc[5, "minutes"] = np.nan
    model.fit(train, method=method, y_col="target")
    out = model.transform(test)
    assert out.index.equals(test.index)
    assert "cluster" not in test
    assert np.isfinite(out[["pc1", "pc2"]]).all().all()
    assert model.kmeans_.n_clusters == max(model.silhouette_scores_, key=model.silhouette_scores_.get)


def test_profiles():
    model = ClusterProfiler(["minutes"], ["device"], cluster_col_name="group", k_range=[2, 3, 4])
    labeled = model.fit_transform(sample())
    _, table = model.summarize_to_table(labeled, ["minutes"], ["device"])
    assert sorted(table.n) == [80, 80, 80]
    assert (table.mean_KL > 1).all()
    assert table.summary.str.contains("Lift=").all()
    assert table.distinctiveness_score.max() > table.mean_KL.max()


def test_single_feature():
    model = ClusterProfiler(["minutes"], [], k_range=[1, 3, 300])
    assert (model.fit_transform(sample()).pc2 == 0).all()
    assert set(model.silhouette_scores_) == {3}


def test_invalid_k():
    with pytest.raises(ValueError, match="valid k"):
        ClusterProfiler(["minutes"], [], k_range=[1, 300]).fit(sample())


def test_rf_target_exclusion():
    with pytest.raises(ValueError, match="target"):
        ClusterProfiler(["minutes"], []).fit(sample(), "rf", "minutes")
