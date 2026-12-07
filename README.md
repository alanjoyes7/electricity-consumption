# Household Electricity Profiles

An exploratory KDD pipeline that groups minute-level household power readings into consumption profiles. The Streamlit dashboard compares **K-means** cluster counts and visualizes the selected profiles with **PCA**.

[Open the hosted electricity dashboard](https://alanjoyes-electricity.onrender.com/)

## Run it

Requires Python 3.11+.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python kdd_pipeline.py --sample-size 10000 --clusters 3
python -m streamlit run app.py
```

The first run downloads the [UCI Individual Household Electric Power Consumption dataset](https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption) into `data/`. You can also place the extracted `household_power_consumption.txt` there. The CLI defaults to 50,000 source rows and three clusters.

## What to inspect

- **Data cleaning** compares source rows with retained readings and reports missing values.
- **Cluster evaluation** compares inertia, silhouette score, and Davies–Bouldin index across candidate cluster counts.
- **Profile interpretation** compares cluster sizes, the original electrical measurements, and a two-dimensional PCA projection.

A validation run over the first 10,000 records with three clusters produced a silhouette score of 0.357 and a Davies–Bouldin index of 0.975. These exploratory groups describe readings from one household in a contiguous time slice. The sample is chronological, so these values depend on the selected row count.

In the dashboard, use **When each cluster occurs** to compare the hourly mix and download its aggregate CSV.
