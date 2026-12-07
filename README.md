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

The dashboard uses a bundled, compressed sample of the first 50,000 source readings. The CLI downloads the [UCI Individual Household Electric Power Consumption dataset](https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption) into `data/`. You can also place the extracted `household_power_consumption.txt` there. The CLI defaults to 50,000 source rows and three clusters.

## What to inspect

- **Data cleaning** compares source rows with retained readings and reports missing values.
- **Cluster evaluation** compares inertia, silhouette score, and Davies–Bouldin index across candidate cluster counts.
- **Profile interpretation** compares cluster sizes, the original electrical measurements, and a two-dimensional PCA projection.

A validation run over the first 10,000 records with three clusters produced a silhouette score of 0.357 and a Davies–Bouldin index of 0.975. These exploratory groups describe readings from one household in a contiguous time slice. The sample is chronological, so these values depend on the selected row count.

The dashboard estimates silhouette scores from up to 1,500 readings, while the CLI uses up to 5,000. In the dashboard, use **When each cluster occurs** to compare the hourly mix and download its aggregate CSV.

## Dataset attribution

The bundled sample contains the header and first 50,000 rows of the original file, with no edits to the measurements. The sample is redistributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Georges Hebrail and Alice Berard, [Individual Household Electric Power Consumption](https://doi.org/10.24432/C58K54), UCI Machine Learning Repository.

The hosted demo links to optional accounts. See the [portfolio account setup](https://github.com/alanjoyes7/alanjoyes7#optional-portfolio-accounts) to activate email/password authentication with Firebase Spark. The public demo remains available and does not share or sync its sample data with the account page.
