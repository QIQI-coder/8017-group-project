# A Data Mining Framework for Online Retail: Customer Segmentation, Market Basket Analysis, and Predictive Modeling on the UCI Online Retail Dataset

**Author(s):** [Group member names]

**Affiliation:** [Department / Course], [University]

**Date:** November 2026

---

## Abstract

Online retail platforms generate large volumes of transactional data that encode rich behavioral patterns about customers and products. This paper presents a comprehensive data-mining pipeline applied to the UCI *Online Retail* dataset — 541,909 transactions from a UK-based online retailer recorded between December 2010 and December 2011. Following the CRISP-DM process, we address five analytical tasks: (i) tiered data cleaning and exploratory analysis, (ii) RFM-based customer segmentation via K-means, (iii) market basket analysis using association rule mining, (iv) product clustering and daily sales forecasting, and (v) customer churn prediction. For every task we compare multiple algorithms under a common evaluation protocol rather than relying on a single model. Key findings include: four well-separated customer segments (silhouette score 0.380) in which a small "Core VIP" group (12.9% of customers) drives a disproportionate share of revenue; 159 strong association rules (peak lift 15.18) that reveal actionable cross-selling bundles; a star/long-tail product structure; a daily-orders forecasting model that reduces the mean-absolute error by 54% relative to a naive baseline; and a churn classifier reaching an AUC of 0.796. Notably, simpler linear models outperform tree ensembles (XGBoost, LightGBM) on the small-sample, near-linear predictive tasks, underscoring the principle that model complexity should be matched to sample size. All experiments are reproducible with a fixed random seed, and the complete source code is provided.

**Keywords:** data mining, RFM segmentation, association rules, clustering, sales forecasting, churn prediction, CRISP-DM

---

## 1. Introduction

E-commerce has become a dominant retail channel, and every transaction leaves a digital trace. Mining these traces enables retailers to answer questions with direct business value: which customers are most valuable, which products are frequently bought together, how demand evolves over time, and which customers are at risk of leaving. However, raw transaction data is noisy and high-dimensional, and naive analyses can mislead decision-making. A systematic data-mining methodology is therefore essential.

This project applies a complete data-mining workflow to the widely used UCI *Online Retail* dataset (Chen et al., 2012). Our objective is twofold. First, we aim to demonstrate an end-to-end, reproducible pipeline that transforms raw transactional records into actionable business insights. Second, we aim to provide a rigorous methodological study by benchmarking multiple algorithms per task under a consistent evaluation framework.

Our contributions are summarized as follows:

1. **Tiered data governance.** We replace the common "delete any anomalous record" practice with a flag-and-retain strategy that preserves ~140,000 informative records and increases data utilization by 36%.
2. **Multi-model benchmarking.** For clustering, forecasting, and classification we systematically compare competing algorithms (K-means vs. agglomerative vs. DBSCAN; linear models vs. ensembles including XGBoost and LightGBM) and select the best by quantitative metrics.
3. **Leakage-aware experimental design.** We enforce chronological splitting for time-series forecasting and remove label-derived features for classification, avoiding the two most common sources of data leakage.
4. **An empirical counterpoint to the "deeper is better" assumption.** We show that on small-sample, near-linear data, simple linear models generalize better than gradient-boosted trees.

The remainder of the paper is organized as follows. Section 2 reviews related work. Section 3 describes the dataset and preprocessing. Section 4 details the methodology of each analytical task. Section 5 presents and analyzes the results. Section 6 discusses limitations and business implications, and Section 7 concludes.

---

## 2. Related Work

**Customer segmentation.** The RFM model (Recency, Frequency, Monetary) is a classical framework for quantifying customer value (Fader et al., 2005). Clustering techniques such as K-means (MacQueen, 1967) are commonly applied to RFM features to derive interpretable customer tiers. Chen et al. (2012) applied RFM-based segmentation to the very dataset used in this study.

**Association rule mining.** The Apriori algorithm (Agrawal & Srikant, 1994) is the foundational method for discovering frequent itemsets, improved later by FP-Growth (Han et al., 2000), which avoids repeated database scans via a compact FP-tree structure. The support–confidence–lift framework remains the standard for evaluating rule interestingness.

**Clustering.** Beyond K-means, density-based clustering (DBSCAN; Ester et al., 1996) and hierarchical agglomerative clustering are widely used alternatives, each with distinct assumptions about data geometry. The silhouette coefficient (Rousseeuw, 1987) provides a model-agnostic measure of clustering quality.

**Predictive modeling.** Ensemble methods — random forests (Breiman, 2001), gradient boosting (Friedman, 2001), and their modern implementations XGBoost (Chen & Guestrin, 2016) and LightGBM (Ke et al., 2017) — dominate tabular prediction tasks. Nevertheless, their advantage over linear models is not guaranteed when the sample size is small and the signal is approximately linear, a point we revisit empirically in this paper.

**Process methodology.** The CRISP-DM framework (Wirth & Hipp, 2000) provides the standard process model that structures our work from business understanding through deployment.

---

## 3. Dataset and Data Preprocessing

### 3.1 Dataset Description

We use the UCI *Online Retail* dataset, which records all transactions of a UK-based online retailer between 1 December 2010 and 9 December 2011. The raw dataset contains **541,909** transactions with eight attributes, summarized in Table 1.

**Table 1.** Attributes of the UCI Online Retail dataset.

| Attribute | Description |
|-----------|-------------|
| `InvoiceNo` | 6-digit invoice number; a `C` prefix denotes a cancellation |
| `StockCode` | Unique product code |
| `Description` | Product name |
| `Quantity` | Number of units per transaction (negative for returns) |
| `InvoiceDate` | Date and time of the transaction |
| `UnitPrice` | Price per unit, in GBP |
| `CustomerID` | Customer identifier |
| `Country` | Country of residence |

### 3.2 Tiered Data Cleaning

The raw data contains three categories of "dirty" records: (a) missing `CustomerID` (~135,080 rows from anonymous/guest purchases), (b) negative quantities (9,288 return/cancellation rows), and (c) genuinely invalid rows such as non-positive unit prices and empty descriptions (~2,517 rows).

A naive pipeline would discard all of these, wasting roughly 140,000 records that still encode valuable information about product popularity, temporal trends, and order volume. We instead adopt a **tiered data-governance** strategy:

- **Delete** only the genuinely invalid records (non-positive `UnitPrice` or empty `Description`; 2,517 rows).
- **Flag** (but retain) return records and missing-`CustomerID` records with indicator columns `is_refund` and `has_customer`.
- **Route** the appropriate subset to each downstream module: customer-level analyses (RFM, churn) use the *positive-quantity + has-ID* subset (397,884 rows); basket, clustering, and forecasting use the *positive-quantity* full set; EDA uses the full set to analyze refund rates.

This raises data utilization from ~398K to **539,392** rows (+36%). We further derive features such as `Revenue = Quantity × UnitPrice` and time decompositions (`YearMonth`, `Year`, `Month`, `DayOfWeek`, `Hour`).

### 3.3 Exploratory Data Analysis

After cleaning, the dataset comprises **23,796** orders, **4,371** customers, **3,938** products, and **38** countries, spanning 2010-12-01 to 2011-12-09. Total revenue is **£9,769,872**, with a refund rate of **1.7%**. The United Kingdom accounts for **84.0%** of revenue. Monthly order volume exhibits clear seasonality with a pronounced November–December peak driven by holiday shopping. Orders concentrate on weekdays, with a notable dip on weekends, and the unit-price distribution is heavily right-skewed.

---

## 4. Methodology

We follow the CRISP-DM process: business understanding, data understanding, data preparation, modeling, evaluation, and deployment. Three methodological principles govern all experiments: (1) every task benchmarks at least two algorithms and selects the best by a common metric; (2) time-series data is split chronologically to prevent leakage; and (3) classification features that directly derive the label are excluded. All randomness is controlled by a fixed seed (`random_state = 42`).

### 4.1 RFM Customer Segmentation

The RFM model summarizes each customer by three behavioral quantities: Recency (days since last purchase), Frequency (number of orders), and Monetary (total spend). We compute these relative to a snapshot date one day after the last transaction:

$$R = (\text{snapshot} - t_{last}), \quad F = |\text{orders}|, \quad M = \sum \text{Revenue}$$

Because Frequency and Monetary are heavily right-skewed, we apply a log transform $\tilde{x} = \log(1+x)$ and then standardize to zero mean and unit variance:

$$X = \text{StandardScaler}\!\left(\log(1 + [R, F, M])\right)$$

We cluster the standardized features with K-means ($k=4$, `n_init=10`), minimizing the within-cluster sum of squares:

$$\text{SSE} = \sum_{k=1}^{K}\sum_{x \in C_k} \lVert x - \mu_k \rVert^2$$

Segments are named automatically by ranking cluster centers on R/F/M (low Recency and high Frequency/Monetary indicate higher value). K-means is preferred over DBSCAN here because customer segmentation maps cleanly onto a partition of spherical, roughly homogeneous clusters, and it yields one interpretable tier per customer without manual thresholds.

### 4.2 Market Basket Analysis

We restrict analysis to the UK market (cross-country baskets are not meaningful) and build a binary basket matrix of orders × items over the Top-100 most frequent products. We mine frequent itemsets with both **Apriori** and **FP-Growth** and generate association rules evaluated by three metrics:

$$\text{support}(A \to B) = \frac{|A \cup B|}{N}, \quad
\text{confidence}(A \to B) = \frac{|A \cup B|}{|A|}, \quad
\text{lift}(A \to B) = \frac{\text{confidence}(A \to B)}{\text{support}(B)}$$

Lift is the key metric: it measures how much more likely item B becomes given item A, relative to B's baseline popularity; lift > 1 indicates a genuine positive association that is not merely an artifact of B being popular. Parameters are `min_support = 0.02`, `min_confidence = 0.5`, and `max_len = 3`.

### 4.3 Product Clustering

We aggregate products into four features — quantity sold, revenue, mean unit price, and distinct customer count — and apply the same `log1p` + standardization transform. We benchmark three clustering algorithms and evaluate them with the silhouette coefficient:

$$s(i) = \frac{b(i) - a(i)}{\max(a(i), b(i))}$$

where $a(i)$ is the mean intra-cluster distance (cohesion) and $b(i)$ is the mean nearest-cluster distance (separation); values range in $[-1, 1]$, with higher being better.

### 4.4 Daily Sales Forecasting

The target is daily order count. We engineer calendar features (`dow`, `month`, `day`, `is_weekend`, `is_dec`), lag features (`lag1`, `lag7`), and rolling means (`roll7`, `roll14`, shifted by one step to avoid leakage). We split the series **chronologically** (first 80% for training, last 20% for testing) — random splitting would leak future information into training. We benchmark six models: a mean baseline, linear regression, random forest, gradient boosting, XGBoost, and LightGBM, evaluated by MAE, RMSE, and R²:

$$\text{MAE} = \frac{1}{n}\sum |y_i - \hat{y}_i|, \quad
\text{RMSE} = \sqrt{\frac{1}{n}\sum (y_i - \hat{y}_i)^2}, \quad
R^2 = 1 - \frac{\sum (y_i - \hat{y}_i)^2}{\sum (y_i - \bar{y})^2}$$

### 4.5 Customer Churn Prediction

We define churn as *no purchase in the last 90 days* (churn rate 33.4%). The predictive features are behavioral: Frequency, Monetary, average order value ($M/F$), number of distinct products, average purchase hour, and weekend-order ratio. Crucially, **Recency is excluded** because the label is directly derived from it; including it would constitute label leakage. We benchmark logistic regression, random forest, XGBoost, and LightGBM with a stratified 75/25 train/test split, and evaluate accuracy, precision, recall, F1, and the area under the ROC curve (AUC), which is threshold-independent.

---

## 5. Results

### 5.1 RFM Segmentation

K-means yields a silhouette score of **0.380**, indicating reasonably separated clusters. Table 2 reports the resulting segments.

**Table 2.** RFM customer segments.

| Segment | Customers | Share | Interpretation |
|---------|-----------|-------|----------------|
| Core VIP | 558 | 12.9% | Low recency, high frequency, high spend |
| Active | 1,447 | 33.4% | Recent and moderately frequent |
| Regular | 1,392 | 32.1% | Average engagement |
| Churned / Low-value | 941 | 21.7% | Long inactive, low spend |

The Core VIP group — only 12.9% of customers — contributes a disproportionate share of revenue, which directly motivates targeted retention and loyalty programs.

### 5.2 Association Rules

Apriori and FP-Growth return identical results (323 frequent itemsets) at this data scale. After filtering by confidence ≥ 0.5, **159** strong rules remain. Table 3 lists the top rules by lift.

**Table 3.** Top association rules by lift.

| LHS | RHS | support | confidence | lift |
|-----|-----|---------|------------|------|
| RED RETROSPOT CHARLOTTE BAG + WOODLAND CHARLOTTE BAG | STRAWBERRY CHARLOTTE BAG | 0.0212 | 0.709 | 15.18 |
| RED RETROSPOT CHARLOTTE BAG + WOODLAND CHARLOTTE BAG | CHARLOTTE BAG PINK POLKADOT | 0.0208 | 0.698 | 14.93 |
| STRAWBERRY CHARLOTTE BAG + RED RETROSPOT CHARLOTTE BAG | CHARLOTTE BAG PINK POLKADOT | 0.0219 | 0.688 | 14.72 |
| CHARLOTTE BAG SUKI DESIGN + RED RETROSPOT CHARLOTTE BAG | STRAWBERRY CHARLOTTE BAG | 0.0224 | 0.678 | 14.51 |
| GREEN REGENCY TEACUP + ROSES REGENCY TEACUP | PINK REGENCY TEACUP | 0.0342 | 0.703 | 14.42 |

The highest-lift rules cluster around coordinated product lines (CHARLOTTE handbags and REGENCY teacup-and-saucer sets), revealing that customers buying one color/variant strongly tend to buy the complementary variant — a natural cross-selling opportunity.

### 5.3 Product Clustering

Table 4 compares clustering algorithms. K-means achieves the highest silhouette (0.335), agglomerative clustering is slightly worse (0.304), and DBSCAN fails to produce meaningful clusters — the product feature space is spherically concentrated, so density clustering collapses into a single dominant cluster with only 8 noise points. This negative result is itself methodologically informative: it shows the data is not density-separable.

**Table 4.** Product clustering comparison.

| Algorithm | Silhouette | Clusters | Noise |
|-----------|-----------|----------|-------|
| K-means (k=4) | **0.335** | 4 | 0 |
| Agglomerative (k=4) | 0.304 | 4 | 0 |
| DBSCAN (eps=1.0) | N/A | 1 | 8 |

Using K-means, products split into Star (1,194), Hot (630), Regular (1,149), and Long-tail (949) categories, confirming a pronounced star/long-tail structure.

### 5.4 Daily Sales Forecasting

Table 5 reports forecasting performance. Linear regression achieves the lowest MAE (18.59), a **54% reduction** from the mean baseline (40.72). Tree ensembles underperform, consistent with overfitting on a small (~350-day) sample with strongly linear lag features. The low R² on the test set reflects a year-end demand surge — a form of distribution shift between training and test periods that is inherent to this time series.

**Table 5.** Daily sales forecasting comparison (lower MAE is better).

| Model | MAE | RMSE | R² |
|-------|-----|------|-----|
| Baseline (mean) | 40.72 | 45.59 | −2.50 |
| **Linear Regression** | **18.59** | **23.97** | **0.03** |
| Gradient Boosting | 25.18 | 30.47 | −0.56 |
| Random Forest | 26.25 | 31.62 | −0.68 |
| XGBoost | 27.67 | 32.38 | −0.76 |
| LightGBM | 29.48 | 34.93 | −1.05 |

### 5.5 Customer Churn Prediction

Table 6 reports classification performance. Logistic regression is the best model (AUC 0.796, accuracy 0.734), again outperforming tree ensembles on this small, low-dimensional dataset.

**Table 6.** Churn prediction comparison.

| Model | Accuracy | F1 | AUC |
|-------|----------|----|-----|
| **Logistic Regression** | **0.734** | **0.556** | **0.796** |
| Random Forest | 0.705 | 0.506 | 0.753 |
| LightGBM | 0.689 | 0.496 | 0.744 |
| XGBoost | 0.667 | 0.464 | 0.716 |

The moderate AUC indicates that behavioral features carry real — but not overwhelming — predictive signal for churn, sufficient to support early-warning and retention campaigns.

---

## 6. Discussion

**Model complexity versus sample size.** Across both predictive tasks, the simplest linear models (linear regression, logistic regression) beat XGBoost and LightGBM. This is not an argument against gradient boosting in general, but a reminder that on small samples with near-linear structure and low signal-to-noise ratio, flexible models overfit. The principle of matching model complexity to sample size is a central methodological takeaway.

**The value of negative results.** The failure of DBSCAN on product clustering is reported rather than hidden. It evidences that the product feature space is centrally concentrated rather than density-separable, which is itself a meaningful finding for inventory strategy.

**Distribution shift in forecasting.** The year-end demand surge causes the test period to differ from training. This is a genuine challenge in time-series modeling and points to future work using models with explicit seasonal components (e.g., Prophet) or rolling retraining.

**Business implications.** The results translate into concrete actions: (1) retain the Core VIP segment with loyalty benefits; (2) deploy high-lift bundles (e.g., coordinated CHARLOTTE bags) in recommendation slots; (3) tilt inventory toward star products while bundling long-tail items; and (4) target churn-prone customers identified by the classifier with reactivation offers.

**Limitations.** The dataset spans a single retailer and a single year, limiting external validity. The churn label is a fixed 90-day rule rather than a validated definition, and forecasting uses a relatively short series. These constraints bound the generality of our conclusions.

---

## 7. Conclusion and Future Work

This paper presented a complete, reproducible data-mining pipeline over the UCI Online Retail dataset, covering cleaning, EDA, customer segmentation, market basket analysis, product clustering, sales forecasting, and churn prediction. By benchmarking multiple algorithms per task under a leakage-aware protocol, we obtained robust and actionable insights: a small Core VIP group drives outsized revenue; high-lift rules expose coordinated cross-selling bundles; products follow a star/long-tail structure; daily orders can be forecast with a 54% MAE reduction; and churn is predictable to an AUC of 0.796. A recurring theme is that simple linear models suffice — and even excel — when matched to the data's scale and structure.

Future work could: (i) incorporate seasonal forecasting models (e.g., Prophet or SARIMA) to address the year-end distribution shift; (ii) extend churn modeling with a more granular or survival-based label; (iii) validate the findings on additional retailers or longer time windows; and (iv) package the pipeline into an interactive dashboard for deployment.

---

## References

1. Chen, D., Sain, S. L., & Guo, K. (2012). Data mining for the online retail industry: A case study of RFM model-based customer segmentation using data mining. *Journal of Database Marketing & Customer Strategy Management*, 19(3), 197–208.
2. Fader, P. S., Hardie, B. G. S., & Lee, K. L. (2005). RFM and CLV: Using iso-value curves for customer base analysis. *Journal of Marketing Research*, 42(4), 415–430.
3. MacQueen, J. (1967). Some methods for classification and analysis of multivariate observations. *Proceedings of the Fifth Berkeley Symposium on Mathematical Statistics and Probability*, 1, 281–297.
4. Agrawal, R., & Srikant, R. (1994). Fast algorithms for mining association rules. *Proceedings of the 20th International Conference on Very Large Data Bases (VLDB)*, 487–499.
5. Han, J., Pei, J., & Yin, Y. (2000). Mining frequent patterns without candidate generation. *Proceedings of the 2000 ACM SIGMOD*, 1–12.
6. Ester, M., Kriegel, H.-P., Sander, J., & Xu, X. (1996). A density-based algorithm for discovering clusters in large spatial databases with noise. *Proceedings of the 2nd International Conference on Knowledge Discovery and Data Mining (KDD)*, 226–231.
7. Rousseeuw, P. J. (1987). Silhouettes: A graphical aid to the interpretation and validation of cluster analysis. *Journal of Computational and Applied Mathematics*, 20, 53–65.
8. Breiman, L. (2001). Random forests. *Machine Learning*, 45(1), 5–32.
9. Friedman, J. H. (2001). Greedy function approximation: A gradient boosting machine. *The Annals of Statistics*, 29(5), 1189–1232.
10. Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. *Proceedings of the 22nd ACM SIGKDD*, 785–794.
11. Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., & Liu, T.-Y. (2017). LightGBM: A highly efficient gradient boosting decision tree. *Advances in Neural Information Processing Systems (NeurIPS)*, 30.
12. Wirth, R., & Hipp, J. (2000). CRISP-DM: Towards a standard process model for data mining. *Proceedings of the 4th International Conference on the Practical Applications of Knowledge Discovery and Data Mining*, 29–39.
