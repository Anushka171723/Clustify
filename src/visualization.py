import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
from scipy.cluster.hierarchy import linkage, dendrogram
from sklearn.neighbors import NearestNeighbors
import streamlit as st


def plot_cluster(
        x,
        mode,                 # "Basic_Mode" | "RFM_Mode" | "Manual_Mode"
        algorithm,            # feature data in numerical format
        score,                 #silhouette score
        factor2,               # inertia /eps
        labels,               # cluster labels
        cluster_no,           # selected clusters (for kmeans-like) 
        features,
        segment_map=None         # mapping of cluster label to segment name (optional
):
    st.markdown( f"**Algorithm:** {algorithm} / **Score:** {score} / **Number of Clusters:** {cluster_no} " )
    Left,Right = st.columns(2)
    with Left:
        if algorithm in ["kmeans", "minibatch_kmeans"]:
            elbow_k = list(range(3, 10)) 
            # Plot elbow curve
            fig_l, ax_l = plt.subplots(figsize=(7, 5))
            ax_l.plot(elbow_k, factor2, marker="o")
            ax_l.axvline(cluster_no, color="red", linestyle="--", label=f"k={cluster_no}")
            ax_l.set_title("Elbow Curve")
            ax_l.set_xlabel("Number of Clusters (k)")
            ax_l.set_ylabel("Inertia")
            ax_l.legend()

        elif algorithm == "dbscan":
            # plot k-distance graph
            nn = NearestNeighbors(n_neighbors=10)
            nn.fit(x)
            distances, _ = nn.kneighbors(x)
            k_dist = np.sort(distances[:, -1])  # distance to 10th
            fig_l, ax_l = plt.subplots(figsize=(7, 5))
            ax_l.plot(k_dist)
            ax_l.set_title(f"DBSCAN k-distance Plot (k=10)")
            ax_l.set_xlabel("Points sorted by distance")   
            ax_l.set_ylabel("Distance to 10th Nearest Neighbor")

        elif algorithm == "hierarchical":
            # plot dendogram
            linkage_matrix = linkage(x, method="ward")
            fig_l, ax_l = plt.subplots(figsize=(7, 5))
            dendrogram(linkage_matrix, ax=ax_l, no_labels=True)
            ax_l.set_title("Hierarchical Clustering Dendrogram")
            ax_l.set_xlabel("Samples")
            ax_l.set_ylabel("Distance")

        else:
            ax_l.text(0.5, 0.5, "No specific plot for this algorithm", ha="center", va="center")
            ax_l.axis("off")

        st.pyplot(fig_l, use_container_width=True)
        plt.close(fig_l) 
        
    with Right:
        if mode == "Basic_Mode" or mode == "Manual_Mode" and x.shape[1] == 2:
            fig_r,ax_r = plt.subplots(figsize=(7,5))
            if x.shape[1]<2:
                ax_r.text(0.5, 0.5, "Not enough features to plot clusters", ha="center", va="center")
                ax_r.axis("off")
            else:
                unique_clusters = sorted(np.unique(labels))
                cmap = plt.cm.get_cmap("tab10", len(unique_clusters))

                for i, cid in enumerate(unique_clusters):
                    m = labels == cid
                    seg_name = segment_map.get(cid, "Unknown")  # segment name only
                    ax_r.scatter(
                        x[m, 0], x[m, 1],
                        color=cmap(i),
                        alpha=0.85,
                        s=30,
                        label=seg_name
                    )
                ax_r.set_title("Cluster Visualization 2D", fontsize=12,pad=10)  
                ax_r.set_xlabel(features[0])    
                ax_r.set_ylabel(features[1])
                ax_r.legend(title="customer importance")

        elif mode == "RFM_Mode" or mode == "Manual_Mode" and x.shape[1] >= 3:
            fig_r, ax_r = plt.subplots(figsize=(5, 5), subplot_kw={"projection": "3d"})

            if x.shape[1] < 3:
                ax_r.text(0.5, 0.5, "Need 3 features to plot clusters", ha="center", va="center")
                ax_r.axis("off")
            else:
                unique_clusters = sorted(np.unique(labels))
                cmap = plt.cm.get_cmap("tab10", len(unique_clusters))

                for i, cid in enumerate(unique_clusters):
                    m = labels == cid
                    seg_name = segment_map.get(cid, "Unknown")
                    ax_r.scatter(
                        x[m, 0], x[m, 1], x[m, 2],
                        color=cmap(i), alpha=0.85, s=30, label=seg_name
                    )
                ax_r.set_title("Cluster Visualization 3D",fontsize=8,pad=0 )  
                ax_r.set_xlabel(features[0],labelpad=1,fontsize=7)    
                ax_r.set_ylabel(features[1],labelpad=1,fontsize=7)
                ax_r.set_zlabel(features[2],labelpad=-17,fontsize=7,rotation=90)
                fig_r.subplots_adjust(left=0.08, right=0.95, bottom=0.16, top=0.90)
                ax_r.tick_params(axis='x', labelsize=8,pad=5)
                ax_r.tick_params(axis='y', labelsize=8,pad=5)
                ax_r.tick_params(axis='z', labelsize=8,pad=5)
                ax_r.legend(title="Customer Importance", fontsize=7, title_fontsize=8, loc="best")



        st.pyplot(fig_r, use_container_width=True)
        plt.close(fig_r)
