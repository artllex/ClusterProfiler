# Author: Arkadiusz Pajda <arkadiusz.pajda.97@onet.pl>
# License: BSD 3 clause

import numpy as np
import pandas as pd
from typing import List, Dict, Tuple, Union, Callable, Optional

from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, silhouette_samples
from sklearn.decomposition import PCA
from umap import UMAP
from sklearn.ensemble import RandomForestClassifier
import matplotlib.pyplot as plt
from matplotlib import cm

AggFunc = Union[str, Callable[[pd.Series], float]]
ColSpec = Union[AggFunc, List[AggFunc], List[Tuple[str, AggFunc]], 
                Dict[str, AggFunc]]



class ClusterProfiler:
    """
    Minimalny pipeline:
      - fit(df, method='baseline'|'pca'|'rf', y_col=None)
      - transform(df) -> df + ['cluster','pc1','pc2']
      - fit_transform(df, ...) -> jw. w jednym kroku
      - summarize_to_table(ds, ...) -> (ds_out, summary_table)
        * ds_out = df + ['cluster','pc1','pc2','cluster_title']
        * summary_table = ['cluster','cluster_title','n',
        'distinctiveness_score','mean_KL', 
        ...agg_spec..., ...computed...]

    ZASADY:
      - Podsumowania: liczby = HIGH/LOW + mean (bez 'd'); 
      kategorie = Lift.
      - Jeśli agg_spec pusty/None → średnie dla wszystkich 
      num_features obecnych w ds.
    """

    def __init__(
        self,
        num_features: List[str],
        cat_features: List[str],
        cluster_col_name: str = "cluster",
        k_range: range = range(3, 9),
        random_state: int = 42,
        pca_variance: float = 0.90,
        rf_top_k: int = 40,
        sample_size_for_k: int = 20_000,
        kl_eps: float = 1e-9,
    ):
        self.num_features = list(num_features)
        self.cat_features = list(cat_features)
        self.cluster_col_name = cluster_col_name
        self.k_range = k_range
        self.random_state = random_state
        self.pca_variance = pca_variance
        self.rf_top_k = rf_top_k
        self.sample_size_for_k = sample_size_for_k
        self.kl_eps = kl_eps
        self.umap_: Optional[object] = None      # embedding do klastrowania
        self.umap_vis_: Optional[object] = None  # embedding 2D do wizualizacji
        self.umap_params = dict(
            n_components=10,        # wymiar do k-means (np. 10)
            n_neighbors=30,         # 15–50 zwykle OK
            min_dist=0.1,           # 0.0–0.5; mniejsze = ciaśniejsze skupiska
            metric="cosine",        # często lepsze przy OHE
            random_state=self.random_state
        )
        self.umap_vis_params = dict(
            n_components=2, n_neighbors=30, min_dist=0.1, metric="cosine",
            random_state=self.random_state
        )
        self._num_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ])
        try:
            self._cat_pipe = Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("ohe", OneHotEncoder(handle_unknown="ignore", 
                                      sparse_output=False))
            ])
        except TypeError:  # starsze sklearn
            self._cat_pipe = Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("ohe", OneHotEncoder(handle_unknown="ignore", sparse=False))
            ])

        self.preprocess = ColumnTransformer(
            [("num", self._num_pipe, self.num_features),
             ("cat", self._cat_pipe, self.cat_features)],
            remainder="drop",
            verbose_feature_names_out=False
        )

        # artefakty po fit
        self.method_: Optional[str] = None
        self.kmeans_: Optional[KMeans] = None
        self.pca_: Optional[PCA] = None      # dla method='pca'
        self.pca_vis_: Optional[PCA] = None  # 2D do rysunku
        self.rf_importances_: Optional[pd.DataFrame] = None
        self._feat_names_: Optional[np.ndarray] = None

    # ---------- core ----------
    def _choose_k(self, X: np.ndarray) -> int:
        X_eval = X
        if X.shape[0] > self.sample_size_for_k:
            rs = np.random.RandomState(self.random_state)
            idx = rs.choice(X.shape[0], self.sample_size_for_k, replace=False)
            X_eval = X[idx]
        best_k, best_score = None, -1
        for k in self.k_range:
            km = KMeans(n_clusters=k, n_init=20, 
                        random_state=self.random_state)
            labels = km.fit_predict(X_eval)
            score = silhouette_score(X_eval, labels)
            if score > best_score:
                best_k, best_score = k, score
        return best_k

    def _top_rf_indices(self, top_k: int) -> List[int]:
        top = self.rf_importances_.head(top_k)["feature"].tolist()
        name_to_idx = {f: i for i, f in enumerate(self._feat_names_)}
        return [name_to_idx[f] for f in top if f in name_to_idx]

    def fit(self, df: pd.DataFrame, method: str = "baseline", 
            y_col: Optional[str] = None):
        self.method_ = method
        X_full = self.preprocess.fit_transform(df)
        self._feat_names_ = self.preprocess.get_feature_names_out()

        if method == "baseline":
            X_used = X_full
        elif method == "pca":
            self.pca_ = PCA(n_components=self.pca_variance, 
                            random_state=self.random_state)
            X_used = self.pca_.fit_transform(X_full)
        elif method == "rf":
            if not y_col or y_col not in df.columns:
                raise ValueError("Dla method='rf' podaj y_col (binarne 0/1).")
            y = df[y_col].fillna(0).astype(int).values
            rf = RandomForestClassifier(
                n_estimators=300, random_state=self.random_state,
                n_jobs=-1, class_weight="balanced_subsample"
            ).fit(X_full, y)
            imp = rf.feature_importances_
            self.rf_importances_ = (
                pd.DataFrame({"feature": self._feat_names_, "importance": imp})
                .sort_values("importance", ascending=False)
                .reset_index(drop=True)
            )
            X_used = X_full[:, self._top_rf_indices(self.rf_top_k)]
        elif method == "umap":
            if UMAP is None:
                raise ImportError("Zainstaluj umap-learn: pip install umap-learn")
            # embedding do klastrowania (10D)
            self.umap_ = UMAP(**self.umap_params).fit(X_full)
            X_used = self.umap_.transform(X_full)
            # embedding 2D do wizualizacji
            self.umap_vis_ = UMAP(**self.umap_vis_params).fit(X_full)

        elif method == "rf_umap":
            if UMAP is None:
                raise ImportError("Zainstaluj umap-learn: pip install umap-learn")
            if not y_col or y_col not in df.columns:
                raise ValueError("Dla 'rf_umap' podaj y_col (0/1).")
            # RF → wybór cech
            y = df[y_col].fillna(0).astype(int).values
            rf = RandomForestClassifier(
                n_estimators=300, random_state=self.random_state,
                n_jobs=-1, class_weight="balanced_subsample"
            ).fit(self.preprocess.transform(df), y)
            imp = rf.feature_importances_
            self.rf_importances_ = (
                pd.DataFrame({"feature": self.preprocess.get_feature_names_out(), "importance": imp})
                .sort_values("importance", ascending=False).reset_index(drop=True)
            )
            idx = self._top_rf_indices(self.rf_top_k)
            X_rf = self.preprocess.transform(df)[:, idx]
            # UMAP na „odchudzonych” cechach
            self.umap_ = UMAP(**self.umap_params).fit(X_rf)
            X_used = self.umap_.transform(X_rf)
            self.umap_vis_ = UMAP(**self.umap_vis_params).fit(X_rf)
        else:
            raise ValueError("method ∈ {'baseline','pca','rf'}")

        k = self._choose_k(X_used)
        self.kmeans_ = KMeans(n_clusters=k, n_init=20, 
                              random_state=self.random_state).fit(X_used)
        self.pca_vis_ = PCA(n_components=2, 
                            random_state=self.random_state).fit(X_used)
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        if self.method_ is None or self.kmeans_ is None:
            raise RuntimeError("Najpierw fit().")

        # 1) Preprocess zawsze raz
        X_full = self.preprocess.transform(df)

        # 2) Wybór reprezentacji do klastrowania
        idx_rf = None  # dla gałęzi RF zapamiętamy indeksy
        if self.method_ == "baseline":
            X_used = X_full

        elif self.method_ == "pca":
            if self.pca_ is None:
                raise RuntimeError(
                    "Brak modelu PCA — czy wywołano fit(method='pca')?"
                    )
            X_used = self.pca_.transform(X_full)

        elif self.method_ == "rf":
            if self.rf_importances_ is None:
                raise RuntimeError("Brak importancji RF — czy wywołano "
                                   "fit(method='rf', y_col=...)?")
            idx_rf = self._top_rf_indices(self.rf_top_k)
            X_used = X_full[:, idx_rf]

        elif self.method_ == "umap":
            if self.umap_ is None:
                raise RuntimeError(
                    "Brak modelu UMAP — czy wywołano fit(method='umap')?"
                    )
            X_used = self.umap_.transform(X_full)

        elif self.method_ == "rf_umap":
            if self.rf_importances_ is None or self.umap_ is None:
                raise RuntimeError("Brak RF/UMAP — czy wywołano "
                                   "fit(method='rf_umap', y_col=...)?")
            idx_rf = self._top_rf_indices(self.rf_top_k)
            X_rf = X_full[:, idx_rf]
            X_used = self.umap_.transform(X_rf)

        else:
            raise ValueError("Nieznana metoda.")

        # 3) Przypisanie klastrów
        labels = self.kmeans_.predict(X_used)
        out = df.copy()
        out[self.cluster_col_name] = labels

        # 4) Współrzędne 2D do wizualizacji
        if self.method_ in ("umap", "rf_umap") and self.umap_vis_ is not None:
            # UMAP-2D
            if self.method_ == "rf_umap":
                if idx_rf is None:
                    idx_rf = self._top_rf_indices(self.rf_top_k)
                X_rf = X_full[:, idx_rf]
                X2d = self.umap_vis_.transform(X_rf)
            else:  # "umap"
                X2d = self.umap_vis_.transform(X_full)
        else:
            # PCA-2D (klasycznie)
            if self.pca_vis_ is None:
                raise RuntimeError(
                    "Brak modelu PCA do wizualizacji (pca_vis_)."
                    )
            X2d = self.pca_vis_.transform(X_used)

        out["pc1"], out["pc2"] = X2d[:, 0], X2d[:, 1]
        return out

    def fit_transform(
            self, 
            df: pd.DataFrame, 
            method: str = "baseline", 
            y_col: Optional[str] = None
            ) -> pd.DataFrame:
        """
        Skrót: fit(...), a potem transform(...). 
        Zwraca ds = df + ['cluster','pc1','pc2'].
        - method: 'baseline' | 'pca' | 'rf'
        - y_col: tylko dla method='rf' 
        (kolumna 0/1 do selekcji cech)
        """
        self.fit(df, method=method, y_col=y_col)
        return self.transform(df)


    # ---------- helpers ----------
    @staticmethod
    def _cohen_d(m1, s1, n1, m2, s2, n2) -> Optional[float]:
        if (any(pd.isna(v) for v in [m1, s1, n1, m2, s2, n2]) 
            or n1 < 2 or n2 < 2):
            return None
        denom = (n1 + n2 - 2)
        if denom <= 0:
            return None
        s_pooled = np.sqrt(
            ((n1 - 1) * (s1 ** 2) + (n2 - 1) * (s2 ** 2)) / denom
        )
        if not s_pooled or s_pooled == 0 or pd.isna(s_pooled):
            return None
        return (m1 - m2) / s_pooled

    def _kl_divergence(self, p: pd.Series, q: pd.Series) -> float:
        idx = p.index.union(q.index)
        p = p.reindex(idx, fill_value=0).astype(float) + self.kl_eps
        q = q.reindex(idx, fill_value=0).astype(float) + self.kl_eps
        p = p / p.sum()
        q = q / q.sum()
        mask = (p > 0) & (q > 0)
        return float(np.sum(p[mask] * np.log(p[mask] / q[mask])))

    @staticmethod
    def _normalize_colspec(
        col: str, 
        spec: ColSpec
        ) -> Dict[str, Tuple[str, AggFunc]]:
        """
        Konwertuj spec kolumny 
        do named-agg: {'col__alias': (col, func), ...}
        """
        named = {}
        def add(alias: str, func: AggFunc): named[
            f"{col}__{alias}"
            ] = (col, func)
        if isinstance(spec, dict):
            for alias, func in spec.items():
                add(str(alias), func)
        elif isinstance(spec, (list, tuple)):
            for item in spec:
                if isinstance(item, tuple) and len(item) == 2:
                    alias, func = item
                    add(str(alias), func)
                elif isinstance(item, str):
                    add(item, item)
                else:
                    add(getattr(item, "__name__", "func"), item)
        else:
            if isinstance(spec, str):
                add(spec, spec)
            else:
                add(getattr(spec, "__name__", "func"), spec)
        return named

    # ---------- ONE-STOP: summary + tabela ----------
    def summarize_to_table(
        self,
        ds: pd.DataFrame,
        num_features: List[str],
        cat_features: List[str],
        agg_spec: Optional[Dict[str, ColSpec]] = None,
        computed: Optional[Dict[str, Callable[[pd.DataFrame], 
                                              pd.Series]]] = None,
        # progi/format dla summary:
        max_num: int = 2,
        min_num_effect: float = 0.40,
        min_cat_lift_delta: float = 0.30,
        min_cat_share: float = 0.15,
        min_nonnull_frac: float = 0.50,
        max_chars: int = 360,
        max_cat_per_feature: int = 3,
        round_digits: int = 3
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Zwraca:
        ds_out: = ds (bez żadnych „tytułów”, nic nie dorzucamy)
        summary_table: ['cluster','summary','n',
        'distinctiveness_score','mean_KL', 
        <agg_spec...>, <computed...>]
        - 'summary' to pełny tekst z summarize() (bez skracania).
        - jeśli agg_spec jest None/puste -> mean 
        dla wszystkich num_features obecnych w ds.
        """
        clcol = self.cluster_col_name
        if clcol not in ds.columns:
            raise KeyError(f"Brak kolumny klastra: {clcol}")

        # 1) Pełne summary + metryki odrębności
        summaries, scores_df = self.summarize(
            ds,
            num_features=num_features,
            cat_features=cat_features,
            max_num=max_num,
            min_num_effect=min_num_effect,
            min_cat_lift_delta=min_cat_lift_delta,
            min_cat_share=min_cat_share,
            min_nonnull_frac=min_nonnull_frac,
            max_chars=max_chars,
            max_cat_per_feature=max_cat_per_feature
        )
        summary_df = pd.DataFrame(
            [{"cluster": cl, "summary": txt} for cl, txt in summaries.items()]
            )
        out = scores_df.merge(summary_df, on="cluster", how="left")

        # 2) n per klaster (zawsze przydatne – także dla computed)
        n_per = (ds.groupby(clcol, dropna=False).size().rename("n")
                 .reset_index().rename(columns={clcol: "cluster"}))
        out = out.merge(n_per, on="cluster", how="left")

        # 3) Agregaty (agg_spec) — gdy puste, mean dla numerycznych
        if not agg_spec:
            present_nums = [c for c in (num_features or []) if c in ds.columns]
            agg_spec = {c: "mean" for c in present_nums}

        if agg_spec:
            named_aggs = {}
            for col, spec in agg_spec.items():
                if col in ds.columns:
                    named_aggs.update(self._normalize_colspec(col, spec))
            if named_aggs:
                agged = (ds.groupby(clcol, dropna=False).agg(**named_aggs)
                            .reset_index().rename(columns={clcol: "cluster"}))
                # zaokrąglij liczby
                for c in agged.columns:
                    if (c != "cluster" 
                        and pd.api.types.is_numeric_dtype(agged[c])):
                        agged[c] = agged[c].round(round_digits)
                out = out.merge(agged, on="cluster", how="left")

        # 4) Kolumny wyprowadzane (computed)
        if computed:
            for new_col, func in computed.items():
                out[new_col] = func(out)

        # 5) Kolejność kolumn
        base = ["cluster", "summary", "n", "distinctiveness_score", "mean_KL"]
        other = [c for c in out.columns if c not in base]
        out = out[base + other]

        ds_out = ds.copy()
        return ds_out, out

    def summarize(
        self,
        ds: pd.DataFrame,
        num_features: List[str],
        cat_features: List[str],
        max_num: int = 2,
        min_num_effect: float = 0.40,
        min_cat_lift_delta: float = 0.30,
        min_cat_share: float = 0.15,
        min_nonnull_frac: float = 0.50,
        max_chars: int = 360,
        max_cat_per_feature: int = 3,
    ) -> Tuple[Dict[object, str], pd.DataFrame]:
        """
        Zwraca:
        - summaries: {cluster -> pełny tekst summary}
        - scores_df: DataFrame z metrykami: cluster, 
        distinctiveness_score, mean_KL
        NUM: filtrujemy po |d| >= min_num_effect (Cohen's d), 
        ale w tekście NIE pokazujemy 'd' — tylko HIGH/LOW + mean.
        CAT: pokazujemy udziały i Lift (słowo 'Lift', nie 'L').
        """
        clcol = self.cluster_col_name
        if clcol not in ds.columns:
            raise KeyError(f"Brak kolumny klastra: {clcol}")

        # global stats
        num_feats = [c for c in num_features if c in ds.columns]
        gnum = {
            c: {
                "mean": pd.to_numeric(ds[c], errors="coerce").mean(),
                "std":  pd.to_numeric(ds[c], errors="coerce").std(ddof=1),
                "n":    pd.to_numeric(ds[c], errors="coerce").notna().sum(),
            } for c in num_feats
        }
        gcat = {
            c: ds[c].astype("object").value_counts(
                normalize=True, dropna=False
                )
            for c in cat_features if c in ds.columns
        }

        def _pretty(col: str) -> str:
            mapping = {
                "ttv": "TTV",
                "ttv_per_pax": "TTV per client",
                "pax": "Group size (PAX)",
                "daytostart": "Lead time (days)",
                "pred_score": "Prediction score",
                "kanal": "Channel",
                "is_exotic": "Exotic",
                "country_name": "Destination",
                "new_contractor_name": "Tour operator",
                "style": "Style",
            }
            return mapping.get(col, col.replace("_", " ").title())

        summaries, score_rows = {}, []
        for cl, grp in ds.groupby(clcol, dropna=False):
            bullets, used_ds, kl_vals = [], [], []

            # ---------- NUMERIC: HIGH/LOW;  ----------
            num_items = []
            for c in num_feats:
                x = pd.to_numeric(grp[c], errors="coerce").dropna()
                if x.empty or (x.size / max(len(grp), 1)) < min_nonnull_frac:
                    continue
                m1, s1, n1 = x.mean(), x.std(ddof=1), x.size
                m2, s2, n2 = gnum[c]["mean"], gnum[c]["std"], gnum[c]["n"]
                # Cohen's d do progu
                d = self._cohen_d(m1, s1, n1, m2, s2, n2)
                if d is None or abs(d) < min_num_effect:
                    continue
                used_ds.append(abs(d))
                flag = "HIGH" if d > 0 else "LOW"
                num_items.append(
                    (abs(d), f"{flag} {_pretty(c)} (mean={m1:.0f})")
                    )
            # top N po sile efektu
            for _, txt in sorted(
                num_items, key=lambda t: t[0], reverse=True
                )[:max_num]:
                bullets.append(txt)

            # ---------- CATEGORICAL: Lift + KL ----------
            for c in [c for c in cat_features if c in grp.columns]:
                loc = grp[c].astype("object").value_counts(
                    normalize=True, dropna=False
                    )
                glob = gcat.get(c, None)
                if glob is None or loc.empty:
                    continue

                # KL dla całej cechy
                kl_vals.append(self._kl_divergence(loc, glob))

                picks = []
                for val, share in loc.items():
                    g = glob.get(val, 0.0)
                    lift = (share / g) if g and g > 0 else np.nan
                    if pd.isna(lift):
                        continue
                    delta = abs(lift - 1.0)
                    if share >= min_cat_share and delta >= min_cat_lift_delta:
                        # preferuj nadreprezentacje
                        score = (1 if lift > 1 else 0) * 10 + share * delta
                        arrow = "↑" if lift > 1 else "↓"
                        picks.append(
                            (score, 
                             f"{val} {arrow} ({share:.0%}, Lift={lift:.2f})")
                             )
                if picks:
                    picks = sorted(picks, 
                                   key=lambda z: z[0], 
                                   reverse=True)[:max_cat_per_feature]
                    bullets.append(
                        f"{_pretty(c)}: " + ", ".join([p[1] for p in picks])
                        )

            # pełne summary
            text = " • ".join(bullets)
            if len(text) > max_chars:
                text = text[:max_chars-1].rstrip() + "…"
            summaries[cl] = text if text else "(no distinct signals)"

            # metryki odrębności
            avg_abs_d = float(np.mean(used_ds)) if used_ds else 0.0
            mean_KL   = float(np.mean(kl_vals)) if kl_vals else 0.0
            score_rows.append({
                "cluster": cl,
                "distinctiveness_score": round(avg_abs_d + mean_KL, 3),
                "mean_KL": round(mean_KL, 3)
            })

        scores_df = (pd.DataFrame(score_rows)
                    .sort_values(["distinctiveness_score","mean_KL"],
                                  ascending=False)
                    .reset_index(drop=True))
        return summaries, scores_df

    @staticmethod
    def _normalize_colspec(
        col: str, 
        spec: ColSpec
        ) -> Dict[str, Tuple[str, AggFunc]]:
        """
        Zamienia spec dla jednej kolumny na dict: 
        {"<col>__<alias>": (col, func), ...}
        Wspiera: stringi ('mean'), callable, 
        listy mieszane, dict alias->func, listy (alias, func).
        """
        named = {}
        def add(alias: str, func: AggFunc):
            named[f"{col}__{alias}"] = (col, func)

        if isinstance(spec, dict):
            for alias, func in spec.items():
                add(str(alias), func)
        elif isinstance(spec, (list, tuple)):
            for item in spec:
                if isinstance(item, tuple) and len(item) == 2:
                    alias, func = item
                    add(str(alias), func)
                elif isinstance(item, str):
                    add(item, item) # "mean" → (col, "mean")
                else:
                    add(getattr(item, "__name__", "func"), item)
        else:
            if isinstance(spec, str):
                add(spec, spec)
            else:
                add(getattr(spec, "__name__", "func"), spec)
        return named
    
# 1) PCA/UMAP 2D scatter
    @staticmethod
    def plot_clusters_2d(ds: pd.DataFrame, cluster_col="cluster", title=None,
                        annotate_centroids=True, s=18, alpha=0.65):
        if not {"pc1","pc2",cluster_col}.issubset(ds.columns):
            raise KeyError("Potrzebne kolumny: 'pc1','pc2' oraz kolumna klastra.")
        labels = ds[cluster_col].astype(int).values
        uniq = np.sort(ds[cluster_col].unique())
        cmap = cm.get_cmap("tab10", len(uniq))

        plt.figure(figsize=(9,7))
        for i, cl in enumerate(uniq):
            sub = ds[ds[cluster_col]==cl]
            plt.scatter(sub["pc1"], sub["pc2"], s=s, alpha=alpha, label=f"Cl {cl}", c=[cmap(i)])

        if annotate_centroids:
            cents = ds.groupby(cluster_col)[["pc1","pc2"]].mean()
            for i, (cl, row) in enumerate(cents.iterrows()):
                plt.scatter(row["pc1"], row["pc2"], s=180, marker="X", edgecolor="k", linewidth=0.8, c=[cmap(list(uniq).index(cl))])
                plt.text(row["pc1"], row["pc2"], f"  Cl {cl}", va="center", fontsize=10)

        plt.title(title or "Clusters in 2D (pc1/pc2)")
        plt.xlabel("pc1"); plt.ylabel("pc2")
        plt.legend(frameon=False, ncol=2)
        plt.grid(alpha=0.15)
        plt.tight_layout()
        plt.show()

    # 2) Silhouette (ocena „zwartość vs. separacja” klastrów w tej samej przestrzeni X_2D)
    @staticmethod
    def plot_silhouette_from_2d(ds: pd.DataFrame, cluster_col="cluster", title=None):
        if not {"pc1","pc2",cluster_col}.issubset(ds.columns):
            raise KeyError("Potrzebne kolumny: 'pc1','pc2' oraz kolumna klastra.")
        X = ds[["pc1","pc2"]].values
        y = ds[cluster_col].astype(int).values
        s_avg = silhouette_score(X, y)
        s_vals = silhouette_samples(X, y)

        plt.figure(figsize=(8,6))
        y_lower = 10
        uniq = np.sort(ds[cluster_col].unique())
        cmap = cm.get_cmap("tab10", len(uniq))

        for i, cl in enumerate(uniq):
            sv = s_vals[y==cl]
            sv.sort()
            size = len(sv)
            y_upper = y_lower + size
            plt.fill_betweenx(np.arange(y_lower, y_upper), 0, sv, alpha=0.7, color=cmap(i))
            plt.text(-0.04, y_lower + 0.5*size, f"Cl {cl}")
            y_lower = y_upper + 10

        plt.axvline(s_avg, color="k", linestyle="--", linewidth=1)
        plt.xlabel("Silhouette coefficient"); plt.ylabel("Samples")
        plt.title(title or f"Silhouette plot (avg={s_avg:.3f})")
        plt.tight_layout()
        plt.show()

    # 3) „Czystość” klastrów względem etykiety (np. returned=True/False) — mała tabela + wykres słupkowy
    @staticmethod
    def plot_label_mix(ds: pd.DataFrame, label_col: str, cluster_col="cluster", normalize=True):
        if not {label_col, cluster_col}.issubset(ds.columns):
            raise KeyError(f"Brak kolumn: '{label_col}' i/lub '{cluster_col}'.")
        tab = (pd.crosstab(ds[cluster_col], ds[label_col], normalize='index' if normalize else False)
                .sort_index())
        ax = tab.plot(kind="bar", figsize=(9,5), alpha=0.85)
        ax.set_title(f"Cluster × {label_col} " + ("(row %)" if normalize else "(counts)"))
        ax.set_xlabel("cluster"); ax.set_ylabel("%" if normalize else "count")
        plt.xticks(rotation=0); plt.legend(title=label_col, frameon=False)
        plt.grid(axis="y", alpha=0.2); plt.tight_layout(); plt.show()
        return tab


#%%
# 1. Co się dzieje, gdy używasz method="rf"

# 👉 wtedy w grę wchodzi feature selection 
# (selekcja cech) przez RandomForest:

#Preprocessing
#Wszystkie numeryczne kolumny są imputowane 
# (mediana) i standaryzowane, a kategoryczne – 
# zamieniane na one-hot encodery. 
# Powstaje więc macierz cech X_full.

#RandomForestClassifier
#Jeśli podasz y_col (np. returned jako 0/1), 
# to na X_full trenuje się klasyfikator RandomForest.
#RandomForest ma wbudowaną miarę ważności 
# cech (feature importance), która mówi, 
# jak mocno dana cecha pomaga w przewidywaniu celu.

#Top-K cech
#Z rankingu cech wybierane jest np. TOP-40 (parametr rf_top_k). 
# Tylko te kolumny zostają użyte do klastrowania.

#Clustering
#Dopiero na tych cechach (X_used) 
# uruchamiasz KMeans → dostajesz podział na klastry.

#💡 Efekt: klastrowanie nie bierze pod uwagę wszystkich zmiennych, 
# tylko te najbardziej istotne dla zadanego celu (y_col).
#Czyli to nie jest „czyste” unsupervised learning, 
# tylko taki semi-supervised clustering — 
# kształtujesz przestrzeń pod kątem zmiennej, 
# która Cię interesuje.

if __name__ == "__main__":
    if False: 
        df = None
            # upewnij się, że masz boolean:
        df["returned"] = df["returnat"].notna()

        num_features=["ttv","ttv_per_pax","pax","daytostart","pred_score"]
        cat_features=["style","kanal","is_exotic","country_name"]

        # 1) klastrowanie
        cp = ClusterProfiler(num_features=num_features, 
                            cat_features=cat_features, 
                            cluster_col_name="cluster")
        ds = cp.fit_transform(df, method="rf", y_col="returned")

        # 2) summary_table z pełnym summary + agregaty + computed
        agg_spec = {
            "ttv": "sum",                 # suma TTV
            "pred_score": "mean",         # średni pred_score
            "returned": ["mean", "sum"],  # liczba powrotów i odsetek
            "size": "size"                # liczba numerów
        }
        computed = {
            # expected = avg(pred_score) * n
            "expected": lambda d: (
                d.get("pred_score__mean", 0).fillna(0) * d.get("n", 0)
                ).round().astype("Int64")
        }

        ds, summary_table = cp.summarize_to_table(
            ds,
            num_features=num_features + ["pred_score"],
            cat_features=cat_features,
            agg_spec=agg_spec,
            computed=computed,
            max_num=2,
            min_num_effect=0.40,
            min_cat_lift_delta=0.30,
            min_cat_share=0.15,
            max_cat_per_feature=3,
            max_chars=360
        )

        # 2D podgląd klastrów
        cp.plot_clusters_2d(ds, cluster_col="cluster", title="RF+UMAP → KMeans: clusters")

        # Silhouette w przestrzeni 2D (pc1/pc2 z UMAP-vis)
        cp.plot_silhouette_from_2d(ds, cluster_col="cluster")

        # Rozkład etykiety 'returned' w klastrach (procentowo) + zwrot tabeli
        mix = cp.plot_label_mix(ds, label_col="returned", cluster_col="cluster", normalize=True)
        print(mix.round(3))