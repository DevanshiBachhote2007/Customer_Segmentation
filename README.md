<p align="center">
  <img src="assets/header.gif" alt="Customer Segmentation Header" width="100%">
</p>

<h1 align="center">🛍️ Customer Segmentation using Unsupervised Learning</h1>

<p align="center">
  <b>Practical Exam — Set A | Red &amp; White Skill Education</b><br>
  <i>Grouping 5,350 customers into meaningful segments using RFM features and 3 clustering algorithms — so marketing stops sending the same offer to everyone.</i>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.13-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/Pandas-Data_Analysis-150458?style=for-the-badge&logo=pandas&logoColor=white" alt="Pandas">
  <img src="https://img.shields.io/badge/scikit--learn-Clustering-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white" alt="scikit-learn">
  <img src="https://img.shields.io/badge/Jupyter-Notebook-F37626?style=for-the-badge&logo=jupyter&logoColor=white" alt="Jupyter">
</p>

---

## 🔘 Quick Access Buttons

<p align="center">
  <a href="CustomerSegmentation_UnsupervisedLearning.ipynb"><img src="https://img.shields.io/badge/🐍_Python_File-Notebook-3776AB?style=for-the-badge" alt="Python Notebook"></a>
  <a href="assets/Practical_Exam_Set_A_Question.pdf"><img src="https://img.shields.io/badge/📄_Question_File-Exam_PDF-DB2777?style=for-the-badge" alt="Question PDF"></a>
  <a href="assets/Unsupervised_Learning_Theory.pdf"><img src="https://img.shields.io/badge/📚_Theory_File-Theory_PDF-059669?style=for-the-badge" alt="Theory PDF"></a>
  <a href="https://drive.google.com/your-video-link-here"><img src="https://img.shields.io/badge/🎬_Video_Explanation-Watch_Video-DC2626?style=for-the-badge&logo=youtube&logoColor=white" alt="Video Explanation"></a>
</p>

<p align="center">
  <a href="https://archive.ics.uci.edu/dataset/502/online+retail+ii"><img src="https://img.shields.io/badge/🗄️_Dataset-UCI_Repository-0F766E?style=for-the-badge" alt="Dataset UCI"></a>
  <a href="https://www.kaggle.com/datasets/mashlyn/online-retail-ii-uci"><img src="https://img.shields.io/badge/🗄️_Dataset-Kaggle_Mirror-20BEFF?style=for-the-badge&logo=kaggle&logoColor=white" alt="Dataset Kaggle"></a>
  <a href="summary_report.md"><img src="https://img.shields.io/badge/📝_Summary_Report-Read-7C3AED?style=for-the-badge" alt="Summary Report"></a>
</p>

> ⚠️ **Note for the Video button:** Replace `https://drive.google.com/your-video-link-here` in this README with your own recorded video link (Google Drive set to *Anyone with the link can view*, or YouTube *Unlisted*), and name the file `Practical_Exam_YourName_GRID.mp4` as per the exam instructions.

---

## 📑 Table of Contents

- [1. Project Overview](#1-project-overview)
- [2. Business Problem](#2-business-problem)
- [3. Dataset](#3-dataset)
- [4. Project Pipeline](#4-project-pipeline)
- [5. Step 1 — Loading, Cleaning & EDA](#5-step-1--loading-cleaning--eda)
- [6. Step 2 — RFM Feature Engineering & Preprocessing](#6-step-2--rfm-feature-engineering--preprocessing)
- [7. Step 3 — K-Means Clustering](#7-step-3--k-means-clustering)
- [8. Step 4 — Agglomerative Hierarchical Clustering](#8-step-4--agglomerative-hierarchical-clustering)
- [9. Step 5 — DBSCAN Clustering](#9-step-5--dbscan-clustering)
- [10. Step 6 — Algorithm Comparison](#10-step-6--algorithm-comparison)
- [11. Customer Segments & Personas](#11-customer-segments--personas)
- [12. Business Recommendation](#12-business-recommendation)
- [13. Deployment — Saved Pipeline & `predict_segment()`](#13-deployment--saved-pipeline--predict_segment)
- [14. How to Run This Project](#14-how-to-run-this-project)
- [15. Repository Structure](#15-repository-structure)
- [16. Key Code Snippets](#16-key-code-snippets)
- [17. Challenges Faced & Learnings](#17-challenges-faced--learnings)
- [18. Future Scope](#18-future-scope)
- [19. Exam Deliverables Checklist](#19-exam-deliverables-checklist)
- [20. Video Explanation](#20-video-explanation)

---

## 1. Project Overview

This is a **Customer Segmentation** project based on **Unsupervised Learning**. I worked as a Junior Data Scientist for a large Indian e-commerce company (similar to Flipkart / Meesho). The marketing team was sending identical promotional emails to all customers, which wastes money and creates spam.

Instead, this project:

1. Takes raw transaction data and engineers **RFM features** per customer.
2. Cleans outliers, fixes skewness, and scales the features.
3. Applies **three clustering algorithms** — K-Means, Agglomerative Hierarchical, and DBSCAN.
4. Compares them with internal evaluation metrics.
5. Converts cluster numbers into **named business personas** with a specific marketing action for each.

**Final result:** K-Means with **k = 4** performed best and produced 4 actionable segments — Champions, Loyal Customers, New Customers, and Hibernating customers.

> **What is Unsupervised Learning?** Unlike supervised learning (where data has a labelled answer `y`), unsupervised learning works on unlabelled data only. The algorithm finds hidden patterns/groups by itself. Clustering is the most common unsupervised task, and that is exactly what this project does.

---

## 2. Business Problem

| Point | Explanation |
|---|---|
| **Problem** | Same promotional mail/offer is sent to 5,000+ customers regardless of their buying behaviour |
| **Impact** | Low conversion, wasted discount cost, customer spam complaints |
| **Solution** | Group customers with similar Recency, Frequency, and Monetary behaviour into segments |
| **Benefit** | Champions get loyalty rewards, New customers get onboarding offers, Hibernating customers get win-back offers — each group gets a relevant message |
| **Question answered** | *"Who are our best customers, who is new, and who has gone inactive — and what should marketing do differently for each?"* |

---

## 3. Dataset

**Name:** Online Retail II (UCI Machine Learning Repository)  
**Links:** [UCI](https://archive.ics.uci.edu/dataset/502/online+retail+ii) · [Kaggle Mirror](https://www.kaggle.com/datasets/mashlyn/online-retail-ii-uci)  
**Source:** A UK-based online retailer, transactions from **2009-12-01 to 2011-12-09**  
**Size:** 1,067,371 transactions, 8 columns (in 2 Excel sheets: *Year 2009-2010* and *Year 2010-2011*)

### 3.1 Columns in the Dataset

| Column | Meaning | Example |
|---|---|---|
| `InvoiceNo` | Invoice / order number (`C` prefix = cancellation) | 489434 |
| `StockCode` | Product code | 85048 |
| `Description` | Product name | 15CM CHRISTMAS GLASS BALL 20 LIGHTS |
| `Quantity` | Units purchased in that row | 12 |
| `InvoiceDate` | Date & time of transaction | 2009-12-01 07:45 |
| `UnitPrice` | Price per unit (file column name is `Price`) | 6.95 |
| `CustomerID` | Unique customer id (file column name is `Customer ID`) | 13085 |
| `Country` | Customer's country | United Kingdom |

### 3.2 Cleaning Rules Applied (as per exam)

1. Keep only `Country == 'United Kingdom'` rows to reduce noise.
2. Drop rows where `CustomerID` is null (guest checkouts can't be segmented).
3. Drop rows where `Quantity <= 0` (returns/cancellations).
4. Drop rows where `UnitPrice <= 0`.
5. Create a new column:

$$
\text{TotalPrice} = \text{Quantity} \times \text{UnitPrice}
$$

**Result:** 1,067,371 rows → **725,250 rows → 5,350 unique customers**.

---

## 4. Project Pipeline

The complete flow of the project, from raw Excel file to a saved, ready-to-use model:

```mermaid
flowchart TD
    A["Download Online Retail II<br/>from UCI (2 Excel sheets)"] --> B["Load both sheets<br/>Rename Price to UnitPrice<br/>Customer ID to CustomerID"]
    B --> C["Clean data<br/>UK only, drop null CustomerID<br/>drop Quantity less than or equal 0<br/>drop UnitPrice less than or equal 0"]
    C --> D["Create TotalPrice<br/>Quantity x UnitPrice"]
    D --> E["EDA<br/>Histograms, country counts<br/>monthly transactions, Pareto check"]
    E --> F["Build RFM Table<br/>Recency, Frequency, Monetary<br/>1 row per customer"]
    F --> G["Preprocessing<br/>IQR outlier capping<br/>log1p transform<br/>StandardScaler scaling"]
    G --> H{"Choose Clustering<br/>Algorithm"}
    H --> I["K-Means<br/>Elbow + Silhouette to pick k = 4"]
    H --> J["Hierarchical<br/>Dendrogram, Ward linkage<br/>Compare 3 linkages"]
    H --> K["DBSCAN<br/>k-NN plot for eps<br/>Grid search eps x min_samples"]
    I --> L["Compare All 3 Algorithms<br/>Silhouette, Davies-Bouldin<br/>Calinski-Harabasz"]
    J --> L
    K --> L
    L --> M["Pick Best Model<br/>K-Means k = 4"]
    M --> N["Assign Business Personas<br/>Champions, Loyal, New, Hibernating"]
    N --> O["Save Pipeline with joblib<br/>rfm_scaler.pkl<br/>customer_segmentation_model.pkl"]
    O --> P["predict_segment function<br/>New customer RFM to segment"]
```

**How to read this pipeline:**

- **Left to right is the data journey:** raw transactions become RFM rows, then scaled features, then clusters, then named business segments.
- **Preprocessing is not optional:** K-Means, Hierarchical, and DBSCAN all use distances, so unscaled Monetary values (in thousands) would dominate Frequency (in units). That is why scaling is done before any clustering.
- **Three algorithms are compared fairly** on the *same* scaled RFM features, so the final recommendation is evidence-based, not a guess.
- **The pipeline ends with deployment files** (`.pkl`), so a new customer's segment can be predicted without re-running the whole notebook.

<p align="center">
  <img src="assets/graphs_showcase.gif" alt="Graphs showcase animation" width="85%">
  <br><i>Animated preview of the key graphs in this project (full-size images are in <code>assets/images/</code>)</i>
</p>

---

## 5. Step 1 — Loading, Cleaning & EDA

### 5.1 Univariate Analysis

![EDA histograms](assets/images/eda_quantity_price_histograms.png)

- `Quantity`, `UnitPrice`, and `TotalPrice` are all **strongly right-skewed** — most orders are small, a few are very large.
- That is why the x-axis is plotted on a **log scale**; on a normal scale almost all bars would be squeezed on the left side.
- Takeaway: the raw data needs transformation before clustering (done later with capping + log).

![Top 10 countries](assets/images/top10_countries.png)

- The United Kingdom dominates with **981,330 rows**, far above the next country (EIRE, 17,866). This justifies the exam instruction to keep only UK customers — other countries are too small to segment reliably.

![Transactions per month](assets/images/transactions_per_month.png)

- Transactions spike every **Nov–Dec** — clear Christmas shopping seasonality in both 2010 and 2011.
- Business insight: campaigns around festive season will naturally see higher order volume.

![Total spend per customer](assets/images/total_spend_per_customer.png)

- Total spend per customer is also highly skewed: most customers spend a little, a small group spends a lot.
- **Pareto check:** the top **1,300 customers (24.3%) drive 80% of total revenue** (total revenue ≈ 14,723,148). This is close to the classic 80–20 rule and proves why treating every customer equally is a mistake.
- Top frequent buyers reach up to **336 orders** (Customer 12748), while the median customer has only 3 orders.

---

## 6. Step 2 — RFM Feature Engineering & Preprocessing

### 6.1 RFM Formulas

For every `CustomerID`, using reference date **2011-12-31**:

$$
\text{Recency} = \left( \text{2011-12-31} - \max(\text{InvoiceDate}) \right) \text{ in days}
$$

$$
\text{Frequency} = \text{number of unique } \text{InvoiceNo} \text{ per customer}
$$

$$
\text{Monetary} = \sum \text{TotalPrice} = \sum (\text{Quantity} \times \text{UnitPrice})
$$

| Feature | Median | Max (before capping) | Interpretation |
|---|---|---|---|
| Recency | 119 days | 759 days | Half the customers bought within the last ~4 months |
| Frequency | 3 orders | 336 orders | Most customers are occasional buyers |
| Monetary | ~850 | 608,821 | One wholesale-type outlier (Customer 12346) inflates the max |

### 6.2 Outlier Handling — IQR Capping (Winsorization)

Boxplots before capping show extreme points, especially in Monetary:

![Boxplots before capping](assets/images/boxplots_before_capping.png)

IQR formula and capping rule used for each column:

$$
\text{IQR} = Q3 - Q1 \qquad\qquad \text{Upper Limit} = Q3 + 3 \times \text{IQR}
$$

> Values **above** the upper limit are set *equal to* the upper limit (winsorization). Rows are **not dropped** — the customer still exists, only the extreme value is capped.

| Column | Upper limit | Values capped |
|---|---|---|
| Recency | 1470.0 | 0 (limit above max value 759) |
| Frequency | 25.0 | 189 customers |
| Monetary | 7851.1 | 327 customers |

![Boxplots after capping](assets/images/boxplots_after_capping.png)

### 6.3 Log Transformation (`log1p`)

$$
x' = \ln(1 + x)
$$

Applied to Frequency and Monetary because both are right-skewed. The `1 +` (log1p) avoids `log(0)` problems.

![RFM histograms before log](assets/images/rfm_histograms_before_log.png)
![RFM histograms after log](assets/images/rfm_histograms_after_log.png)

- Frequency skewness: **1.91 → 0.64**
- Monetary skewness: **1.73 → −0.14**

After transformation both distributions are much more symmetrical, which helps distance-based clustering work properly.

### 6.4 Feature Scaling — StandardScaler

$$
z = \frac{x - \mu}{\sigma}
$$

where $\mu$ = mean and $\sigma$ = standard deviation of the feature.

- Applied to `[Recency, Frequency_log, Monetary_log]`.
- Verified after scaling: **mean ≈ 0, std ≈ 1** for all three features.
- ⚠️ **Exam warning (and good practice):** never run clustering on raw RFM values — always scale first.

---

## 7. Step 3 — K-Means Clustering

K-Means groups points around `k` centres. Each point goes to its nearest centre, centres are recomputed as the mean of their points, and this repeats until centres stop moving. Its objective is to minimise within-cluster squared distance:

$$
J = \sum_{j=1}^{k} \sum_{x_i \in C_j} \left\| x_i - \mu_j \right\|^2
$$

where $C_j$ is cluster $j$ and $\mu_j$ is its centre. In simple words: *points should be as close as possible to their own centre.*

### 7.1 Choosing k — Elbow Method + Silhouette Score

![Elbow curve](assets/images/elbow_curve.png)
![Silhouette vs k](assets/images/silhouette_vs_k.png)

| k | Inertia | Silhouette |
|---|---|---|
| 2 | 7645 | 0.433 |
| 3 | 4904 | 0.410 |
| **4** | **3774** | **0.374** |
| 5 | 2969 | 0.384 |
| 6 | 2562 | 0.354 |
| 10 | 1749 | 0.317 |

- **Elbow:** inertia drops sharply until k=4, then flattens → elbow at **k=4**.
- **Silhouette** is highest at k=2, but 2 segments are too general for marketing. At k=4 silhouette is still decent (0.374) and the 4 groups are directly usable as marketing personas.
- ✅ **Decision: k = 4** (`init='k-means++'`, `n_init=20`, `max_iter=500`, `random_state=42`).

### 7.2 K-Means Cluster Visualisation

![K-Means Recency vs Monetary](assets/images/kmeans_recency_vs_monetary.png)
![K-Means Frequency vs Monetary](assets/images/kmeans_frequency_vs_monetary.png)

- In the Frequency vs Monetary plot, Champions (cluster 0) stand out at the top-right: high frequency *and* high spend.
- Hibernating customers (cluster 2) sit at low monetary values regardless of recency.

![K-Means 3D scatter](assets/images/kmeans_3d_scatter.png)

- The 3D view (Recency × Frequency × Monetary) shows the groups occupy different regions of RFM space — they are genuinely different customer types, not random slices.

---

## 8. Step 4 — Agglomerative Hierarchical Clustering

Agglomerative clustering starts with every point as its own cluster and repeatedly merges the two nearest clusters, building a tree called a **dendrogram**. Cutting the tree at a chosen distance decides the final number of clusters.

![Dendrogram](assets/images/hierarchical_dendrogram.png)

- Dendrogram plotted with `truncate_mode='level', p=5` for readability (5,350 points cannot be drawn one-by-one).
- A horizontal **cut line at distance ≈ 60** (between the last merges at 43.2 and 82.9) gives **4 clusters** — the same k as K-Means, so the comparison is fair.

### 8.1 Linkage Comparison (same n_clusters = 4)

| Linkage | Idea | Silhouette |
|---|---|---|
| **Ward** ✅ best | Minimises within-cluster variance; compact, balanced clusters | **0.371** |
| Average | Uses average distance between clusters | 0.364 |
| Complete | Uses maximum distance; tends to make unequal clusters | 0.307 |

![Hierarchical Recency vs Monetary](assets/images/hierarchical_recency_vs_monetary.png)
![Hierarchical 3D scatter](assets/images/hierarchical_3d_scatter.png)

**Comparison with K-Means:** Ward hierarchical clusters are mostly similar to K-Means — both find a Champions group (low recency, high frequency, high spend). The difference: Ward separates old high-spenders as their own *At-Risk* group, while K-Means merges old customers into *Hibernating*. Same story, slightly different boundaries.

---

## 9. Step 5 — DBSCAN Clustering

DBSCAN is **density-based**: dense regions become clusters, and isolated points are labelled **noise (−1)**. It needs two parameters instead of k:

- **`eps` (ε):** radius around a point within which neighbours are counted.
- **`min_samples`:** minimum neighbours needed for a point to be a dense *core* point.

### 9.1 Choosing eps — k-NN Distance Plot

![k-NN distance plot](assets/images/dbscan_knn_distance_plot.png)

- Distance to the 5th nearest neighbour (`MinPts = 5`) is sorted and plotted.
- The curve stays low, then rises sharply after ~5,000 points. The **elbow ≈ 0.25–0.30** is taken as the starting eps.
- First try (`eps=0.3, min_samples=5`): 5 clusters, but two clusters had only 4 and 6 customers, and noise was 130 points (2.4%).

### 9.2 Grid Search & Heatmap

![DBSCAN heatmap](assets/images/dbscan_heatmap.png)

Grid searched over `eps = [0.3, 0.5, 0.7, 1.0, 1.5]` × `min_samples = [3, 5, 8, 10]`, computing silhouette on **non-noise points only**:

- Best silhouette: **`eps=0.5, min_samples=5` → 0.333**, but only **2 clusters**.
- `eps ≥ 0.7` merged everything into 1 cluster, so silhouette is **NaN** (blank cells in the heatmap) — silhouette needs at least 2 clusters.
- Final DBSCAN: 2 clusters, noise = 26 customers (0.5%).

![DBSCAN Recency vs Monetary](assets/images/dbscan_recency_vs_monetary.png)
![DBSCAN 3D scatter](assets/images/dbscan_3d_scatter.png)

**Noise points explained:** the 26 noise customers have *high* mean Monetary (3469) but *old* Recency (450 days) and low Frequency (4.2). They are likely wholesale/VIP-type buyers who are so different from everyone else that they fit no cluster. **Marketing should not ignore them** — they may be among the top spenders.

**Limitation found:** DBSCAN could not separate the small Champions group the way K-Means did; it merged most customers into one big cluster. RFM data is not strongly density-separated, so DBSCAN is a poor fit here.

---

## 10. Step 6 — Algorithm Comparison

### 10.1 Evaluation Formulas

**Silhouette Score** — for point $i$, with $a(i)$ = mean distance to its own cluster and $b(i)$ = mean distance to the nearest other cluster:

$$
s(i) = \frac{b(i) - a(i)}{\max(a(i),\, b(i))} \qquad (\text{range } -1 \text{ to } 1,\ \text{higher is better})
$$

**Davies–Bouldin Index** — average ratio of within-cluster scatter to between-cluster separation. **Lower is better.**

**Calinski–Harabasz Index:**

$$
CH = \frac{SS_B / (k-1)}{SS_W / (n-k)} \qquad (\text{higher is better})
$$

where $SS_B$ is between-cluster dispersion, $SS_W$ is within-cluster dispersion, $n$ = points, $k$ = clusters.

### 10.2 Results Table

| Algorithm | Final Parameters | Clusters | Silhouette ↑ | Davies-Bouldin ↓ | Calinski-Harabasz ↑ | Noise % |
|---|---|---|---|---|---|---|
| **K-Means** ✅ | k=4, n_init=20 | 4 | **0.374** | 0.905 | **5797** | 0% |
| Agglomerative (Ward) | n=4, linkage=ward | 4 | 0.371 | **0.879** | 4867 | 0% |
| DBSCAN | eps=0.5, min_samples=5 | 2 | 0.333* | 1.027* | 3121* | 0.49% |

\* DBSCAN metrics computed on non-noise points only.

**Ranking & conclusion:**

1. 🥇 **K-Means — best overall:** highest silhouette and Calinski-Harabasz; clusters are compact and well separated.
2. 🥈 **Hierarchical (Ward) — close second:** marginally better Davies-Bouldin, but slower and almost identical segments.
3. 🥉 **DBSCAN — weakest here:** only 2 useful clusters, cannot isolate Champions; density assumption does not match RFM data.

### 10.3 K-Means Stability Check

K-Means was re-run with 5 different `random_state` values (0, 7, 21, 42, 99):

```
Mean silhouette: 0.374 ± 0.0000
```

The score barely changes, so the result is **stable** and not dependent on one lucky random start.

---

## 11. Customer Segments & Personas

Cluster numbers alone mean nothing — this table converts the K-Means clusters into business personas using their **original (unscaled) RFM means**, sorted by Monetary descending:

| Cluster | Persona | Customers | Recency ↓ | Frequency ↑ | Monetary ↑ | Who are they? |
|---|---|---|---|---|---|---|
| 0 | 🏆 **Champions** | 1,109 | 65.1 | 15.1 | 5232.6 | Bought recently, order very often, spend the most — VIPs |
| 3 | 💚 **Loyal Customers** | 1,684 | 139.8 | 4.8 | 1551.4 | Repeat buyers with medium-high spend |
| 1 | 🌱 **New Customers** | 1,138 | 130.9 | 1.6 | 362.9 | Recent, but only 1–2 orders and low spend |
| 2 | 🌙 **Hibernating** | 1,419 | 521.0 | 1.6 | 455.2 | Haven't bought in a long time, low engagement |

Reading the table: **low Recency + high Frequency + high Monetary = best customer.** Champions are the exact opposite of Hibernating customers on all three measures.

---

## 12. Business Recommendation

> **To: Marketing Director** — Deploy **K-Means (k=4)** for segmentation. It scored best on silhouette and Calinski-Harabasz, is stable across seeds, and produces segments that map directly to marketing actions:

| Segment | Marketing Action |
|---|---|
| 🏆 Champions | Loyalty programme / early access (Flipkart Plus style). Avoid heavy discounts — they already buy. |
| 💚 Loyal Customers | Bundle offers and repeat-purchase coupons to increase basket size. |
| 🌱 New Customers | Welcome offer + push for a second order within 30 days, before they go cold. |
| 🌙 Hibernating | Win-back coupon (e.g. 20% off, 7-day expiry). If no response, reduce mailing frequency to cut spam. |

**Additional data for the next iteration:** product-category preference, age group, city/state, app-vs-website channel, browsing/click behaviour, return history, discount sensitivity, and payment method. RFM tells us *how much* a customer buys; these fields would tell us *why* and *what* they buy.

---

## 13. Deployment — Saved Pipeline & `predict_segment()`

The scaler and the best (K-Means) model are saved with `joblib`, so new customers can be segmented instantly without re-running the notebook:

```python
joblib.dump(scaler, 'rfm_scaler.pkl')
joblib.dump(best_model, 'customer_segmentation_model.pkl')
```

The notebook also contains a `predict_segment(recency, frequency, monetary)` function that applies the **same** capping → log → scaling steps used in training, then returns the cluster label and persona name.

**Tested on 5 hypothetical new customers:**

| # | Recency | Frequency | Monetary | → Cluster | Persona |
|---|---|---|---|---|---|
| 1 | 10 | 20 | 5000 | 0 | Champions |
| 2 | 100 | 5 | 1500 | 3 | Loyal Customers |
| 3 | 120 | 1 | 350 | 1 | New Customers |
| 4 | 500 | 1 | 400 | 2 | Hibernating |
| 5 | 30 | 2 | 200 | 1 | New Customers |

Each hypothetical profile correctly lands in its expected persona — a good sanity check that the saved pipeline works end-to-end.

---

## 14. How to Run This Project

**Step 1 — Clone / download the repository**

```bash
git clone https://github.com/<your-username>/customer-segmentation-unsupervised-learning.git
cd customer-segmentation-unsupervised-learning
```

**Step 2 — Install libraries**

```bash
pip install -r requirements.txt
```

**Step 3 — Get the dataset**

Download `online_retail_II.xlsx` from [UCI](https://archive.ics.uci.edu/dataset/502/online+retail+ii) and place it in the project folder. *(If the file is missing, the notebook downloads and unzips it automatically.)*

**Step 4 — Run the notebook**

Open `CustomerSegmentation_UnsupervisedLearning.ipynb` in Jupyter Notebook / VS Code and run all cells top-to-bottom (**Kernel → Restart & Run All**). Execution takes about 2 minutes (most time is reading the Excel file and the hierarchical linkage on 5,350 customers).

**Step 5 — (Optional) Use the saved model in your own script**

```python
import joblib
scaler = joblib.load('rfm_scaler.pkl')
model = joblib.load('customer_segmentation_model.pkl')
```

---

## 15. Repository Structure

```
customer-segmentation-unsupervised-learning/
│
├── CustomerSegmentation_UnsupervisedLearning.ipynb   ← main notebook (fully executed)
├── README.md                                          ← this file
├── summary_report.md                                  ← short written report (~450 words)
├── requirements.txt                                   ← python libraries
├── rfm_scaler.pkl                                     ← saved StandardScaler
├── customer_segmentation_model.pkl                    ← saved K-Means model
│
└── assets/
    ├── header.gif                                     ← animated header
    ├── footer.gif                                     ← animated footer
    ├── graphs_showcase.gif                            ← animated graph preview
    ├── Practical_Exam_Set_A_Question.pdf              ← exam question file
    ├── Unsupervised_Learning_Theory.pdf               ← theory notes (formulas + concepts)
    └── images/
        ├── eda_quantity_price_histograms.png
        ├── top10_countries.png
        ├── transactions_per_month.png
        ├── total_spend_per_customer.png
        ├── boxplots_before_capping.png
        ├── boxplots_after_capping.png
        ├── rfm_histograms_before_log.png
        ├── rfm_histograms_after_log.png
        ├── elbow_curve.png
        ├── silhouette_vs_k.png
        ├── kmeans_recency_vs_monetary.png
        ├── kmeans_frequency_vs_monetary.png
        ├── kmeans_3d_scatter.png
        ├── hierarchical_dendrogram.png
        ├── hierarchical_recency_vs_monetary.png
        ├── hierarchical_3d_scatter.png
        ├── dbscan_knn_distance_plot.png
        ├── dbscan_heatmap.png
        ├── dbscan_recency_vs_monetary.png
        └── dbscan_3d_scatter.png
```

---

## 16. Key Code Snippets

Full code is in the [notebook](CustomerSegmentation_UnsupervisedLearning.ipynb) — here are the core pieces so the method is clear without opening it.

**① Build the RFM table**

```python
ref_date = pd.Timestamp('2011-12-31')

rfm = uk.groupby('CustomerID').agg(
    Recency=('InvoiceDate', lambda x: (ref_date - x.max()).days),
    Frequency=('InvoiceNo', 'nunique'),
    Monetary=('TotalPrice', 'sum')
).reset_index()
```

**② IQR outlier capping**

```python
for col in ['Recency', 'Frequency', 'Monetary']:
    q1 = rfm[col].quantile(0.25)
    q3 = rfm[col].quantile(0.75)
    up = q3 + 3 * (q3 - q1)
    rfm[col] = np.minimum(rfm[col], up)   # cap, do not drop rows
```

**③ Log transform + scaling**

```python
rfm['Frequency_log'] = np.log1p(rfm['Frequency'])
rfm['Monetary_log']  = np.log1p(rfm['Monetary'])

scaler = StandardScaler()
rfm_scaled = scaler.fit_transform(rfm[['Recency', 'Frequency_log', 'Monetary_log']])
```

**④ K-Means elbow loop**

```python
for k in range(2, 11):
    km = KMeans(n_clusters=k, init='k-means++', n_init=10, random_state=42)
    km.fit(rfm_scaled)
    print(k, km.inertia_, silhouette_score(rfm_scaled, km.labels_))
```

**⑤ DBSCAN grid search**

```python
for eps in [0.3, 0.5, 0.7, 1.0, 1.5]:
    for ms in [3, 5, 8, 10]:
        lab = DBSCAN(eps=eps, min_samples=ms).fit_predict(rfm_scaled)
        mask = lab != -1                       # silhouette on non-noise only
        if len(set(lab[mask])) >= 2:
            sil = silhouette_score(rfm_scaled[mask], lab[mask])
```

**⑥ Predict a new customer's segment**

```python
def predict_segment(recency, frequency, monetary):
    f = min(frequency, up_limit['Frequency'])   # same capping as training
    m = min(monetary, up_limit['Monetary'])
    x = scaler.transform([[recency, np.log1p(f), np.log1p(m)]])
    lab = best_model.predict(x)[0]
    return lab, persona[lab]
```

---

## 17. Challenges Faced & Learnings

1. **Two-sheet Excel file:** The UCI file is split into *Year 2009-2010* and *Year 2010-2011*. Loading only one sheet would silently drop half the data — both sheets must be read and concatenated.
2. **Column name mismatch:** The file uses `Price`, `Customer ID`, and `Invoice`, while the task expects `UnitPrice`, `CustomerID`, and `InvoiceNo`. Renaming at load time avoids confusion everywhere later.
3. **Extreme wholesale outlier:** Customer 12346 spent 608,821 (median ≈ 850). Without capping, this single customer would drag cluster centres and destroy the segmentation.
4. **Silhouette vs business usefulness:** Silhouette alone picks k=2, but 2 segments cannot drive different marketing actions. Choosing k=4 required balancing the metric with interpretability — a key real-world lesson.
5. **DBSCAN silhouette = NaN:** When eps is large, DBSCAN returns a single cluster and silhouette is undefined. The grid code must handle this case instead of crashing.
6. **Noise ≠ unimportant:** DBSCAN's noise points turned out to be old, high-value customers. Labelling them "ignore" would have been a costly business mistake.

---

## 18. Future Scope

- Add richer features: product category, city/state, age group, device/channel, returns, and browsing behaviour.
- Try **semi-supervised refinement** using past campaign response (did a segment actually convert?).
- Build a **real-time scoring API** (e.g. Flask/FastAPI) around `predict_segment()` so every new customer is assigned a persona at sign-up/order time.
- Track **segment migration over time** — e.g. how many New customers become Champions, and how many Champions slip into Hibernating.
- A/B test persona-specific offers to measure uplift versus the old "same mail to everyone" approach.

---

## 19. Exam Deliverables Checklist

| Deliverable | Status | Where |
|---|---|---|
| Fully executed notebook (runs top-to-bottom) | ✅ | `CustomerSegmentation_UnsupervisedLearning.ipynb` |
| RFM table built correctly (1 row/customer) | ✅ | Step 2.1 |
| Elbow curve + silhouette plot for K-Means | ✅ | Step 3.1 |
| Dendrogram with cut line | ✅ | Step 4.1 |
| k-NN distance plot used for DBSCAN eps | ✅ | Step 5.1 |
| Metrics comparison table (all 3 algorithms) | ✅ | Step 6.1 |
| Business personas assigned & justified | ✅ | Steps 3.4, 11 above |
| Saved scaler + model (`.pkl`) | ✅ | `rfm_scaler.pkl`, `customer_segmentation_model.pkl` |
| Summary report | ✅ | `summary_report.md` |
| GitHub repository + README | ✅ | This repo |
| Recorded video (face + screen, 5–10 min) | ⏳ | Record & paste link in [Section 20](#20-video-explanation) |

---

## 20. Video Explanation

<p align="center">
  <a href="https://drive.google.com/your-video-link-here"><img src="https://img.shields.io/badge/🎬_Watch_My_Project_Video-Click_Here-DC2626?style=for-the-badge&logo=youtube&logoColor=white" alt="Watch Video"></a>
</p>

> **Student: replace the link above** with your Google Drive (Anyone-with-link) or YouTube (Unlisted) URL. Recording requirements: MP4/MOV, max 500 MB, 5–10 minutes, facecam picture-in-picture + full screen, file named `Practical_Exam_YourName_GRID.mp4`. In the video, walk through: EDA findings → RFM preprocessing choices → why k=4 → dendrogram cut → DBSCAN eps/noise → final comparison → personas and marketing actions.

---

<p align="center"><b>Tools used:</b> Python · Pandas · NumPy · Matplotlib · Seaborn · Scikit-learn · SciPy · Joblib · Jupyter</p>
<p align="center"><i>Dataset credit: Online Retail II — UCI Machine Learning Repository (Chen, 2019)</i></p>

<p align="center">
  <img src="assets/footer.gif" alt="Footer" width="100%">
</p>
