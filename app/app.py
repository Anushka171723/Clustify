from statistics import mode
from mpl_toolkits.mplot3d import Axes3D
import seaborn as sns 
import streamlit as st
import pandas as pd
import numpy as np
import os
import sys

# Ensure project root is on sys.path so the sibling `src` package imports work
_APP_DIR = os.path.dirname(__file__)
_PROJECT_ROOT = os.path.abspath(os.path.join(_APP_DIR, ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

# Import logic from src modules (UI-only file)
from src.preprocessing import (
    load_file,
    clean_column_names,
    check_rfm,
    handle_outliers,
    numeric_columns,
    detect_basic_columns,
)

from src.clustering import (
    auto_best_clustering,
    build_segment_map,
)

from src.visualization import plot_cluster

# setting up page configuration
st.set_page_config(layout="wide")


                
        

        
st.markdown(
    """
    <style> 
    .heading h1 {text-align : center; color:purple;margin-bottom:30px;}
    
      .stButton button, .stDownloadButton button { border-radius: 12px; }
      div[data-testid="stMetricValue"] { font-size: 1.6rem; }
      .card {
        border-radius: 18px;
        padding: 14px 16px;
        border: 1px solid rgba(255,255,255,0.10);
        background: rgba(255,255,255,0.04);
      }
      .muted { color: rgba(255,255,255,0.70); }
      .small { font-size: 0.92rem; }
      .stButton button, .stDownloadButton button { border-radius: 12px; }
        div[data-testid="stMetricValue"] { font-size: 1.6rem; }
    </style>
    """,
    unsafe_allow_html=True
)


st.markdown(
    """
    <div class= heading>
    <h1>Customer Segmentation Using Clustering</h1>
    </div>
    """ ,
    unsafe_allow_html =True
)

uploaded = st.file_uploader(" ⬆️ Click below to Upload file" , type=["csv", "xlsx", "xls"])
if not uploaded :
    st.info("⬆️ Upload the CSV or Excel file to begin")
    st.stop()
df=load_file(uploaded)

num_cols = numeric_columns(df)

top = st.columns([2, 1, 1, 1])
with top[0]:
    st.markdown('<div class="card"><div class="small muted">Preview</div></div>', unsafe_allow_html=True)
with top[1]:
    st.metric("Rows", f"{len(df):,}")
with top[2]:
    st.metric("Columns", f"{df.shape[1]:,}")
with top[3]:
    st.metric("Numeric cols", f"{len(num_cols):,}")


st.write(df.head(100))
df, clean_original, original_clean = clean_column_names(df)



mode = None
manual_mode = st.toggle("Manual(skip auto-detection)", value=False, help="Toggle on to select features and algorithm manually.")

if not manual_mode:
    basic_info = detect_basic_columns(df)

    if basic_info["basic_clustering"]:
        st.success("Basic clustering features detected!")
        mode = "Basic_Mode"
        col = "customerid"
        features =[]
        features.extend(basic_info["income_cols"])
        features.extend(basic_info["spending_cols"])
        # remove duplicate features
        features = list(set(features))
        original_features = [clean_original.get(f, f) for f in features]

        st.write(f"Identified features for clustering: {original_features}")

        c1,c2,c3 = st.columns([1,1,1])
        with c1:
            st.markdown('<div class="card"><div class="Small Muted">Income features</div></div>', unsafe_allow_html=True)
            col_x = st.selectbox("X_feature",options= original_features, index=0)
            col_x1 = original_clean.get(col_x, col_x)
        with c2:
            st.markdown('<div class="card"><div class="Small Muted">Spending features</div></div>', unsafe_allow_html=True)
            col_y = st.selectbox("Y_feature",options= original_features, index=1)
            col_y1 = original_clean.get(col_y, col_y)
        with c3:
            st.markdown('<div class="card"><div class="small muted">Income features</div></div><br>', unsafe_allow_html=True)
            st.write("hint")
            
        x1=df[[col_x1,col_y1]]
        x1 = x1[x1 > 0]
        x1= handle_outliers(x1).dropna()

        if x1.empty:    
                st.error("After dropping missing values, there are no rows left. Please clean your CSV or pick other columns.")
                st.stop()
           
        x = x1.values
        

        run = st.button("🚀 Run clustering", type="primary")
        if not run:
            st.stop()   
         
        algo, score, labels, no_cluster, factor2  = auto_best_clustering(x, None)
        
        if algo is None:
            st.error("Clustering failed. Please try manual mode or clean your data.")
            st.stop()
        else:
            st.success(f"Best algorithm: {algo} with silhouette score: {score:.2f}")
            segment_map = build_segment_map(x1, labels)
            df["cluster"] = np.nan
            df.loc[x1.index, "cluster"] = labels
            df["Customer_Importance"] = df["cluster"].map(segment_map)

            st.write(df)
            st.write(f"Number of clusters: {no_cluster}")
            plot_cluster(x, mode, algo, score, factor2, labels, no_cluster, [col_x, col_y], segment_map=segment_map)
            


    else:
        st.warning("Basic features not found. Checking RFM...")

        rfm_info = check_rfm(df)

        if rfm_info['rfm_applicable']:
            st.success("RFM features detected!")
            mode = "RFM_Mode"
            features = []
            features.extend(rfm_info['customer_col'])
            features.extend(rfm_info['date_col'])
            features.extend(rfm_info['monetary_col'])   
            features = list(set(features))
            original_features = [clean_original.get(f, f) for f in features]
            st.write(f"Identified features for RFM clustering: {original_features}")
            st.info(" If Receny , Frequency and Moetary column is given directly then press below")
            rfm_direct = st.toggle("RFM columns given directly", value=False)
            if rfm_direct:
                with st.expander("Select RFM columns"):
                    c1,c2,c3 = st.columns([1,1,1])
                    with c1:
                        st.markdown('<div class="card"><div class="Small Muted">Recency</div></div>', unsafe_allow_html=True)
                        col_r = st.selectbox("Recency", options=original_features, index=0)
                        col_r1 = original_clean.get(col_r, col_r)
                    with c2:
                        st.markdown('<div class="card"><div class="Small Muted">Frequency</div></div>', unsafe_allow_html=True)
                        col_f = st.selectbox("Frequency", options=original_features, index=1)
                        col_f1 = original_clean.get(col_f, col_f)
                    with c3:
                        st.markdown('<div class="card"><div class="Small Muted">Monetary Value</div></div>', unsafe_allow_html=True)
                        col_monetary = st.selectbox("Monetary Value", options=original_features, index=2)
                        col_monetary1 = original_clean.get(col_monetary, col_monetary)
                x1 = df[[col_r1, col_f1, col_monetary1]].dropna()
                x1 = x1[x1 > 0]
                if x1.empty:
                    st.error("After dropping missing values, there are no rows left. Please clean your CSV or pick other columns.")
                    st.stop()
                # x1= handle_outliers(x1).dropna()
                x1 = x1.dropna()

                if x1.empty:
                    st.error("After handling outliers, there are no rows left. Please clean your CSV or pick other columns.")
                    st.stop()
                x = x1.values

                

                    
                    

            else:

                st.info("Select the following features as per their labels shown below")
                c1,c2,c3,c4,c5 = st.columns([1,1,1,1,1])
                with c1:
                        st.markdown('<div class="card"><div class="small muted">Customer ID</div></div>', unsafe_allow_html=True)
                        col_cust = st.selectbox("Customer ID", options=original_features, index=0)
                        col_cust1 = original_clean.get(col_cust, col_cust)
                with c2:
                        st.markdown('<div class="card"><div class="small muted">Invoice no.</div></div>', unsafe_allow_html=True)
                        col_invoice_no = st.selectbox("Invoice no.", options=original_features, index=1)
                        col_invoice_no1 = original_clean.get(col_invoice_no, col_invoice_no)
                with c3:
                        st.markdown('<div class="card"><div class="small muted">Invoice Date</div></div>', unsafe_allow_html=True)
                        col_date = st.selectbox("Invoice Date", options=original_features, index=2)
                        col_date1 = original_clean.get(col_date, col_date)
                with c4:
                        st.markdown('<div class="card"><div class="small muted">Quantity</div></div>', unsafe_allow_html=True)
                        col_quantity = st.selectbox("Quantity", options=original_features, index=3)
                        col_quantity1 = original_clean.get(col_quantity, col_quantity)
                with c5:
                        st.markdown('<div class="card"><div class="small muted">Unit Price</div></div>', unsafe_allow_html=True)
                        col_unit = st.selectbox("Unit Price", options=original_features, index=4)
                        col_unit1 = original_clean.get(col_unit, col_unit)


                x1 = df[[col_cust1, col_invoice_no1, col_date1, col_quantity1, col_unit1]].dropna()
                if x1.empty:
                    st.error("After dropping missing values, there are no rows left. Please clean your CSV or pick other columns.")
                    st.stop()
                st.spinner("Calculating RFM features...")
                
                x1 = x1.copy()
                x1[col_date1] = pd.to_datetime(x1[col_date1], errors='coerce')
                x1[col_quantity1] = pd.to_numeric(x1[col_quantity1], errors='coerce')
                x1[col_unit1] = pd.to_numeric(x1[col_unit1], errors='coerce')
                x1 = x1[(x1[col_quantity1] > 0) & (x1[col_unit1] > 0)]
                x1 = x1.dropna(subset=[col_date1, col_quantity1, col_unit1])
                st.write(x1.shape)
                #monetary value = quantity * unit price per transaction
                x1["line_total"] = x1[col_quantity1] * x1[col_unit1]
                # recency reference date is the most recent invoice date in the dataset
                reference_date = x1[col_date1].max() + pd.Timedelta(days=1)
                

                #rfm separate table dataframe
                rfm_df = x1.groupby(col_cust1).agg(
                    Recency=(col_date1, lambda x: (reference_date - x.max()).days),
                    Frequency=(col_invoice_no1, 'nunique'),
                    Monetary=("line_total", 'sum')
                ).reset_index()
                st.info("RFM features calculated successfully.")
                x1 = rfm_df[["Recency", "Frequency", "Monetary"]].dropna()
                # x1 = handle_outliers(x1).dropna()
                if x1.empty:
                    st.error("After handling outliers, there are no rows left. Please clean your CSV or pick other columns.")
                    st.stop()
                st.write(x1.head(100))
                x = x1.values
                
                
            run = st.button("🚀 Run clustering", type="primary")
            if not run:
                st.stop()
            algo, score, labels, no_cluster, factor2  = auto_best_clustering(x, None)
            if algo is None:
                st.error("Clustering failed. Please try manual mode or clean your data.")
                st.stop()
            else:
                st.success(f"Best algorithm: {algo} with silhouette score: {score:.2f}")
                st.write(f"Number of clusters: {no_cluster}")
                
                if rfm_direct:
                    df["cluster"] = np.nan
                    df.loc[x1.index, "cluster"] = labels
                    segment_map = build_segment_map(x1, labels, lower_is_better=[col_r1])
                    df["Customer_Importance"] = df["cluster"].map(segment_map)
                else:
                    rfm_df["cluster"] = np.nan
                    rfm_df.loc[x1.index, "cluster"] = labels
                    segment_map = build_segment_map(x1, labels, lower_is_better=["Recency"])
                    rfm_df["Customer_Importance"] = rfm_df["cluster"].map(segment_map)
                    df=rfm_df
                st.write(df)

                plot_cluster(x, mode, algo, score, factor2, labels, no_cluster, ["Recency", "Frequency", "Monetary"],segment_map=segment_map)
            



        else:
            st.warning("No automatic clustering possible. Switch to manual mode.")
            
elif manual_mode:
    st.info("Manual mode enabled. Please select features manually.")
    mode = "Manual_Mode" 
    original_features = [clean_original.get(f, f) for f in num_cols]
    clean_features = {original_clean.get(f,f) for f in num_cols}
    features = st.multiselect("Select features for clustering", options=original_features, default=original_features[:2],
                              max_selections=5)
   
    if len( features)<2:
        st.error("Please select at least 2 features for clustering.")
        st.stop()
    selected_cols = [original_clean.get(f, f) for f in features]
    x1 = df[selected_cols].dropna()
    if x1.empty:
        st.error("After dropping missing values, there are no rows left. Please clean your CSV or pick other columns.")
        st.stop()
    x1 = x1[x1 > 0]
    x1 = handle_outliers(x1).dropna()
    # x1 = x1.dropna()
    st.write(x1)
    algo = st.selectbox("Select clustering algorithm", options=["kmeans", "dbscan", "hierarchical", "minibatch_kmeans"], index=0)
    run = st.button("🚀 Run clustering", type="primary")
    if not run:
        st.stop()
    algo, score, labels, no_cluster, factor2 = auto_best_clustering(x1.values,algo)
    if algo is None:
        st.error("Clustering failed. Please try different features, algorithm or clean your data.")
        st.stop()
    segment_map = build_segment_map(x1, labels, lower_is_better=["recency"] if "Recency" in features else None)
    st.success(f"Silhouette Score for selected algorithm: {score:.2f} / No. of clusters: {no_cluster}")
    plot_cluster(x1.values, mode, algo, score, factor2, labels, no_cluster, features if len(features)<4 else ["PCA feature 1", "PCA feature 2", "PCA feature 3"], segment_map=segment_map)
    df["cluster"] = np.nan
    df.loc[x1.index, "cluster"] = labels
    df["Customer_Importance"] = df["cluster"].map(segment_map)
    st.write(df)
if mode in ["Basic_Mode", "RFM_Mode", "Manual_Mode"]:
    df = df.dropna(subset=["cluster"])
    # keep original column names for output
    final_df = df.copy()
    final_df.columns = [clean_original.get(c, c) for c in final_df.columns]

    csv_bytes = final_df.to_csv(index=False).encode("utf-8")

    st.download_button(
        "⬇️ Download Final CSV",
        data=csv_bytes,
        file_name="customer_segmentation_final.csv",
        mime="text/csv",
    )

      
            


# # Getting missing values reports using ydata_profiling
# from ydata_profiling import ProfileReport 
# if st.button(" 🧪 Generate Data Profiling Report", type="primary"):
#     profile = ProfileReport(df,title="Automatic Data Analysis ",
#                             explorative=True
#                             )
#     html(profile.to_html(), height=800, scrolling=True)



# run=st.button(" 🚀 Run Clustering", type="primary")

# Getting missing values reports using ydata_profiling
# from ydata_profiling import ProfileReport 

# profile = ProfileReport(df)
# html(profile.to_file("report.html"), height=800, scrolling=True)


    
   


