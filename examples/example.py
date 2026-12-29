import numpy as np
import pandas as pd
from cluster_profiler import ClusterProfiler


def sample():
    rng = np.random.default_rng(42)
    group = np.repeat([0, 1, 2], 80)
    return pd.DataFrame({
        "sessions": rng.normal(10 + group * 25, 2),
        "minutes": rng.normal(8 + group * 12, 2),
        "device": np.choose(group, ["phone", "tablet", "desktop"]),
    })


if __name__ == "__main__":
    data = sample()
    model = ClusterProfiler(["sessions", "minutes"], ["device"], k_range=range(2, 6))
    labeled = model.fit_transform(data)
    _, profiles = model.summarize_to_table(labeled, model.num_features, model.cat_features)
    print("Silhouette by k", model.silhouette_scores_)
    print(profiles[["cluster", "n", "summary"]].to_string(index=False))
