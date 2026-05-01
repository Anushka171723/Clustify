import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering, MiniBatchKMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA

label_sets = {
    3: ["High", "Medium", "Low"],
    4: ["Very High", "High", "Low", "Very Low"],
    5: ["Extremely High", "High", "Average", "Low", "Extremely Low"],
    6: ["Extremely High", "Very High", "High", "Low", "Very Low", "Extremely Low"],
    7: ["Extremely High", "Very High", "High", "Average", "Low", "Very Low", "Extremely Low"],
    8: ["Extremely High", "Very High", "High", "Above Average", "Below Average", "Low", "Very Low", "Extremely Low"],
    9: ["Extremely High", "Very High", "High", "Above Average", "Average", "Below Average", "Low", "Very Low", "Extremely Low"],
}


def build_segment_map(x_df, labels, lower_is_better=None):
    lower_is_better = set(lower_is_better or [])
    tmp = x_df.copy()
    tmp["cluster"] = labels

    profile = tmp.groupby("cluster").mean(numeric_only=True)

    scaled = pd.DataFrame(
        MinMaxScaler().fit_transform(profile),
        index=profile.index,
        columns=profile.columns
    )

    score = 0
    for c in scaled.columns:
        score += (1 - scaled[c]) if c in lower_is_better else scaled[c]

    ordered = score.sort_values(ascending=False).index.tolist()
    names = label_sets[len(ordered)]
    cmap = {cid: names[i] for i, cid in enumerate(ordered)}

    return cmap


def auto_best_clustering(data, algorithm: None):

    results = {}
    algo = algorithm

    # 🔹 1. Scale data
    scaler = StandardScaler()
    data_scaled = scaler.fit_transform(data)

    # 🔹 2. Reduce dimension (for speed + stability)
    if data_scaled.shape[1] > 3:
        pca = PCA(n_components=min(3, data_scaled.shape[1]))
        data_reduced = pca.fit_transform(data_scaled)
    else:
        data_reduced = data_scaled

    n = len(data)
    
    if algo is not None:
        algos = [algo]
    else:
        # 🔹 3. Select algorithms based on size
        if n < 1000:
            algos = ["kmeans", "dbscan", "hierarchical"]
        elif n < 4000:
            algos = ["kmeans", "dbscan"]
        elif n < 20000:
            algos = ["kmeans", "minibatch_kmeans"]
        else:
            algos = ["minibatch_kmeans"]

    # ---------------------------
    # 🔹 KMEANS
    # ---------------------------
    if "kmeans" in algos:
        best_score = -1
        best_labels = None
        cluster_size = None
        k_inertia = []

        for k in range(3, 10):
            model = KMeans(n_clusters=k, n_init=10)
            labels = model.fit_predict(data_reduced)
            k_inertia.append(model.inertia_)

            if len(set(labels)) > 1:
                score = silhouette_score(data_reduced, labels)

                if score > best_score:
                    best_score = score
                    best_labels = labels
                    cluster_size = k

        if best_labels is not None:
            results["kmeans"] = (best_score, best_labels, cluster_size, k_inertia)

    # ---------------------------
    # 🔹 MINIBATCH KMEANS
    # ---------------------------
    if "minibatch_kmeans" in algos:
        best_score = -1
        best_labels = None
        cluster_size = None
        k_inertia = []

        for k in range(3, 10):
            model = MiniBatchKMeans(n_clusters=k, batch_size=256)
            labels = model.fit_predict(data_reduced)
            k_inertia.append(model.inertia_)

            if len(set(labels)) > 1:
                score = silhouette_score(data_reduced, labels)

                if score > best_score:
                    best_score = score
                    best_labels = labels
                    cluster_size = k

        if best_labels is not None:
            results["minibatch_kmeans"] = (best_score, best_labels, cluster_size, k_inertia)

    # ---------------------------
    # 🔹 DBSCAN
    # ---------------------------
    if "dbscan" in algos:
        best_score = -1
        best_labels = None
        cluster_size = None
        coarse_range = np.linspace(0.1, 1.0, num=15)
        cluster_size = None
        k_inertia = None

        for eps in coarse_range:
            model = DBSCAN(eps=eps, min_samples=10)
            labels = model.fit_predict(data_reduced)
            n_clusters = len(set(labels)) - (1 if -1 in labels else 0)

            if 3 <= n_clusters <= 9:
                try:
                    score = silhouette_score(data_reduced, labels)

                    if score > best_score:
                        best_score = score
                        best_labels = labels
                        cluster_size = n_clusters
                except:
                    continue 


        if best_labels is not None:
            results["dbscan"] = (best_score, best_labels, cluster_size, k_inertia)

    # ---------------------------
    # 🔹 HIERARCHICAL
    # ---------------------------
    if "hierarchical" in algos:
        best_score = -1
        best_labels = None
        cluster_size = None
        k_inertia = None    

        for k in range(3, 10):
            model = AgglomerativeClustering(n_clusters=k)
            labels = model.fit_predict(data_reduced)

            if len(set(labels)) > 1:
                score = silhouette_score(data_reduced, labels)

                if score > best_score:
                    best_score = score
                    best_labels = labels
                    cluster_size = k

        if best_labels is not None:
            results["hierarchical"] = (best_score, best_labels, cluster_size, k_inertia)

    # ---------------------------
    # 🔹 SELECT BEST
    # ---------------------------
    if not results:
        return None, None, None, None, None

    best_algo = max(results, key=lambda x: results[x][0])
    best_score, best_labels, cluster_size, k_inertia = results[best_algo]

    return best_algo, best_score, best_labels, cluster_size, k_inertia 
