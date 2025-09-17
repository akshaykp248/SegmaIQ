
import streamlit as st
import pandas as pd
from src.preprocess import clean_data
from src.clustering import run_kmeans
from src.classifier import train_classifier
from src.narrative import generate_summary_openai

st.set_page_config(layout="wide")
st.title("🧠 CustomerSegFresh – AI-Powered Customer Segmentation")

uploaded_file = st.file_uploader("Upload your customer dataset (CSV)", type=["csv"])
if uploaded_file:
    df = pd.read_csv(uploaded_file)
    st.write("Preview of uploaded data:")
    st.dataframe(df.head())

    if st.button("Run Segmentation"):
        df_clean = clean_data(df)
        numeric_cols = df_clean.select_dtypes(include='number').columns.tolist()

        st.info(f"Running KMeans clustering on {len(numeric_cols)} numeric features...")
        labels, model, score = run_kmeans(df_clean[numeric_cols], n_clusters=4)
        df_clean['cluster'] = labels

        st.success(f"Clustering completed! Silhouette Score: {score:.3f}")
        st.dataframe(df_clean.head())

        summaries = []
        for cid in sorted(df_clean['cluster'].unique()):
            cluster_df = df_clean[df_clean['cluster'] == cid]
            summary = generate_summary_openai(cid, cluster_df, numeric_cols)
            summaries.append((cid, summary))

        st.markdown("### 📊 Cluster Narratives")
        for cid, text in summaries:
            st.subheader(f"Cluster {cid}")
            st.markdown(text)

        st.download_button("Download Clustered Data", df_clean.to_csv(index=False), file_name="clustered_data.csv")

