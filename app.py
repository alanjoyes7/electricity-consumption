from pathlib import Path
import pandas as pd
import streamlit as st

SAMPLE_FILE = Path(__file__).resolve().parent / "samples" / "household-first-50000.txt.gz"


st.set_page_config(
    page_title="Electricity Consumption Analysis",
    page_icon="⚡",
    layout="wide"
)

st.title("⚡ Electricity Consumption Pattern Analysis")

st.markdown(
    """
    **S5 Data Mining Project**

    Discover electricity consumption patterns using
    data cleaning, preprocessing and K-Means clustering.
    """
)

@st.cache_data(max_entries=2, show_spinner=False)
def analyze(sample_size, selected_k):
    from kdd_pipeline import run_pipeline

    return run_pipeline(
        sample_size=sample_size,
        selected_k=selected_k,
        save_outputs=False,
        source=SAMPLE_FILE,
        silhouette_rows=1500,
    )


st.sidebar.header("Configuration")
st.sidebar.link_button("Log in or sign up", "https://alanjoyes-portfolio.onrender.com/account/?project=electricity")

sample_size = st.sidebar.selectbox(
    "Number of records",
    [10000, 25000, 50000],
    index=0
)

selected_k = st.sidebar.selectbox(
    "Number of clusters",
    [2, 3, 4, 5, 6],
    index=1
)

if st.sidebar.button("Run Data Mining"):

    try:
        with st.spinner("Processing dataset..."):

            output = analyze(sample_size, selected_k)

        st.session_state["output"] = output

    except Exception as error:
        st.error(f"Processing failed: {error}")


if "output" not in st.session_state:

    st.info(
        "Select the sample size and number of clusters "
        "in the sidebar, then click Run Data Mining."
    )

else:

    output = st.session_state["output"]

    raw = output["raw_data"]
    cleaned = output["cleaned_data"]
    results = output["results"]
    evaluation = output["evaluation"]
    metrics = output["metrics"]
    report = output["cleaning_report"]
    features = output["features"]

    # Dataset overview.
    st.header("1. Dataset Overview")

    col1, col2, col3 = st.columns(3)

    col1.metric("Original Records", f"{len(raw):,}")
    col2.metric("Cleaned Records", f"{len(cleaned):,}")
    col3.metric("Removed Records", f"{report['removed_rows']:,}")

    st.subheader("Original Data")
    st.dataframe(raw.head(10), use_container_width=True)

    st.subheader("Missing Values Before Cleaning")

    st.dataframe(
        raw.isnull().sum().rename("Missing Count").to_frame(),
        use_container_width=True
    )

    # Cleaned dataset.
    st.header("2. Cleaned Dataset")

    st.dataframe(
        cleaned.head(10),
        use_container_width=True
    )

    st.download_button(
        "Download Cleaned CSV",
        data=cleaned.to_csv(index=False).encode("utf-8"),
        file_name="cleaned_data.csv",
        mime="text/csv"
    )

    # Model evaluation.
    st.header("3. K-Means Evaluation")

    col1, col2, col3 = st.columns(3)

    col1.metric("Selected K", metrics["K"])

    col2.metric(
        "Silhouette Score",
        f"{metrics['Silhouette Score']:.4f}"
    )

    col3.metric(
        "Davies-Bouldin Index",
        f"{metrics['Davies-Bouldin Index']:.4f}"
    )

    st.subheader("Elbow Method")
    st.line_chart(evaluation, x="K", y="Inertia")

    st.subheader("Silhouette Score Comparison")
    st.line_chart(evaluation, x="K", y="Silhouette Score")
    st.caption("The hosted dashboard estimates silhouette from up to 1,500 readings.")

    st.subheader("Evaluation Table")

    st.dataframe(
        evaluation.round(4),
        use_container_width=True
    )

    # Cluster distribution.
    st.header("4. Cluster Distribution")

    distribution = (
        results["Cluster"]
        .value_counts()
        .sort_index()
    )

    st.bar_chart(distribution)

    # PCA visualization.
    st.header("5. Cluster Visualization")

    points = results.sample(n=min(3000, len(results)), random_state=42).copy()
    points["Profile"] = "Cluster " + points["Cluster"].astype(str)
    st.scatter_chart(points, x="PCA1", y="PCA2", color="Profile")
    st.caption("The chart shows up to 3,000 readings. Downloads include all retained readings.")

    st.caption(
        "PCA explained variance: "
        f"{output['explained_variance']:.2%}"
    )

    # Cluster profiles.
    st.header("6. Cluster Profiles")

    profiles = results.groupby("Cluster")[features].mean()

    st.dataframe(
        profiles.round(3),
        use_container_width=True
    )

    st.subheader("When each cluster occurs")
    timestamps = pd.to_datetime(
        results["Date"].astype(str) + " " + results["Time"].astype(str),
        format="%d/%m/%Y %H:%M:%S",
        errors="coerce",
    )
    observed = results.assign(Hour=timestamps.dt.hour).dropna(subset=["Hour"])
    if not observed.empty:
        hourly = pd.crosstab(observed["Hour"].astype(int), observed["Cluster"], normalize="index")
        hourly.index.name = "Hour of day"
        hourly.columns = [f"Cluster {cluster}" for cluster in hourly.columns]
        st.bar_chart(hourly, stack=True)
        st.caption("Each bar shows the share of retained samples at that hour. Missing hours have no retained readings.")
        st.download_button(
            "Download hourly cluster shares",
            data=hourly.to_csv().encode("utf-8"),
            file_name="hourly_cluster_shares.csv",
            mime="text/csv",
        )

    # Download final output.
    st.header("7. Export Results")

    st.download_button(
        "Download Clustered Dataset",
        data=results.to_csv(index=False).encode("utf-8"),
        file_name="clustered_data.csv",
        mime="text/csv"
    )
