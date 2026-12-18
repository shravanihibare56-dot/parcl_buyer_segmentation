Parcl Co. Limited — AI Buyer Segmentation & Investment Intelligence
An end-to-end machine learning segmentation and interactive BI dashboard analyzing 2,000 real estate buyers, 7,305 completed property sales ($2.52B), and 2,695 available units ($923.0M) across 20 towers (Jan 2024 – Dec 2025) for the Unified Mentor × Parcl Co. Limited capstone project.
> **Live Interactive Dashboard:** [Launch Parcl BI on Streamlit Cloud](https://parclbuyersegmentation-egfujyavocmkyluzdepyqv.streamlit.app/)
> **GitHub Repository:** [github.com/shravanihibare56-dot/parcl-buyer-segmentation](https://github.com/shravanihibare56-dot/parcl-buyer-segmentation)
---
Project Snapshot (STAR Summary)
Situation: Parcl Co. Limited sells residential apartments and commercial offices across domestic and international markets without data-driven buyer segmentation, leading to generic recommendations, undifferentiated outreach, and missed retention opportunities.
Task: Discover statistically validated buyer personas from demographic, financing, geographic, and transactional records; evaluate the initial Project Requirements Document (PRD) hypotheses against actual behavior; and deliver an interactive Streamlit analytics application for stakeholders.
Action: Cleaned and merged `clients.csv` (2,000 rows × 12 cols) with `properties.csv` (10,000 rows × 9 cols) into a 42-column master dataset (`buyer_segmentation_final.csv`); engineered spend, unit-volume, property-mix, and geographic features; benchmarked K-Means and Ward Hierarchical Clustering across both MinMaxScaler and StandardScaler (k = 4 to 6) with PCA dimensionality reduction; and built a 5-tab interactive Streamlit + Plotly web application (`app.py`).
Result: Identified 4 primary strategic segments validated by Ward Hierarchical Clustering (Silhouette = 0.2967, ARI = 0.8980), 6 granular sub-segments achieving peak separation (Silhouette = 0.3711, ARI = 0.8679), and 4 behavioral value tiers via StandardScaler that isolate 51 high-volume bulk buyers ($2.40M avg spend, 7.29 units each) and 701 low-satisfaction core buyers ($826.16M at 1.61/5 avg rating) requiring immediate retention outreach.
---
At a Glance: Key Portfolio Metrics
Metric	Value	Notes
Total Clients Analyzed	2,000	1,897 Individuals (94.85%) · 103 Companies (5.15%)
Total Realized Sales Revenue	$2.52B	Exact: $2,520,750,960.84 across 7,305 sold units
Average / Median Spend per Buyer	$1.26M / $1.22M	Range: $463.6K – $3.65M · Std Dev: $347.8K
Total Units Purchased	7,305	Avg 3.65 units/buyer · Avg price/unit: $347.1K
Portfolio Size & Sell-Through	10,000 units · 73.05%	20 towers · $3.44B total value · 8,547 Apartments / 1,453 Offices
Unsold Inventory	2,695 units ($923.0M)	2,322 Apartments · 373 Offices
Transaction Window	Jan 2024 – Dec 2025	Completed sales dates (`transaction_date`)
Geographic Reach	10 countries · 57 regions	1,538 USA (76.9%, 15 states) · 462 International (23.1%)
Buyer Demographics	Ages 24 – 94 (mean 55.0)	Median age: 56 · Gender: 1,012 M (50.6%) / 988 F (49.4%)
Purpose & Financing	69.25% Home · 36.8% Loan	1,385 Home / 615 Investment · 1,264 Self-Funded / 736 Loan-Backed
Customer Satisfaction	3.03 / 5.00	Uniform spread across scores 1–5 (395 to 417 buyers per level)
---
Methodology — Google PACE Framework
1. Plan
Defined stakeholder questions from the Parcl Co. Limited PRD: identify distinct buyer archetypes, quantify domestic vs. international demand, separate loan-dependent from self-funded behavior, evaluate corporate vs. individual spending, and power a live filterable Streamlit BI suite.
Mapped four initial PRD hypotheses (C1: Global Investors, C2: First-Time / Loan Buyers, C3: Corporate Buyers, C4: Luxury Investors) for empirical validation.
2. Analyze
Audited data integrity across `clients.csv` (2,000 rows, 0 nulls) and `properties.csv` (10,000 rows; 2,695 expected nulls corresponding to `Available` unsold listings).
Standardized date formats, stripped currency formatting from `sale_price`, calculated `price_per_sqft`, and aggregated client-level metrics (`units_bought`, `total_spend`, `avg_unit_price`, `total_sqft`, `avg_sqft`, `office_ratio`, `unique_towers`, `first_purchase_date`, `last_purchase_date`).
Explored distributions across acquisition purpose, loan usage, referral channels, satisfaction scores, country/state revenue concentration, and entity types.
3. Construct
Engineered binary/numeric encodings (`is_international`, `client_type_enc`, `purpose_enc`, `loan_enc`) and age groupings (`age_group`).
Applied two complementary scaling strategies:
MinMaxScaler (highlights discrete strategic splits: International status, Acquisition Purpose, Loan Financing).
StandardScaler (surfaces continuous behavioral extremes: spend intensity, unit volume, office tilt, satisfaction).
Evaluated K-Means and Ward Agglomerative Hierarchical Clustering across `k = 4, 5, 6` using Silhouette Score and Adjusted Rand Index (ARI) for cross-algorithm stability.
Projected clusters into 3D (MinMax PCA: PC1 Loan 24.7%, PC2 Purpose 22.5%, PC3 International 18.8% — 66.0% combined variance) and 2D (Standard PCA: PC1 20.3%, PC2 16.3% — 36.6% combined variance).
Exported the 2,000 × 42 master dataset (`buyer_segmentation_final.csv`) with zero null values and zero duplicate `client_id` records.
4. Execute
Built `app.py` — a multi-tab, responsive Streamlit + Plotly dashboard featuring executive KPI cards, dynamic cascading sidebar filters, custom inline SVG persona cards, 2D/3D PCA projections, sunburst hierarchy, global & US choropleth maps, PRD validation tables, individual client spotlight lookup, and filtered CSV export.
---
Model Validation Benchmarks (n = 2,000)
Scaler + k	K-Means Silhouette	Ward HC Silhouette	ARI (K-Means vs. Ward HC)	Role in Dashboard
MinMax k = 4	0.2967	0.2778	0.8980	Primary Recommended View (highest stability)
MinMax k = 5	0.3443	0.3005	0.7603	Benchmark
MinMax k = 6	0.3711	0.3356	0.8679	Peak Silhouette View (granular loan splits)
Standard k = 4	0.1279	0.0866	0.1893	High-Value Discovery View (bulk & satisfaction tiers)
Standard k = 5	0.1281	0.0863	0.2279	Benchmark
Standard k = 6	0.1252	0.0731	0.2588	Benchmark
> **Why keep both scalers?** MinMax k = 4 cleanly isolates actionable marketing personas driven by `loan_enc` (r = 0.983 with PC1), `purpose_enc` (r = 0.979 with PC2), and `is_international` (r = 0.998 with PC3). StandardScaler complements it by separating spend outliers, commercial office preference, and extreme satisfaction ratings.
---
Discovered Buyer Segments
A. Strategic Segments — MinMaxScaler, k = 4 (`segment_mm4`, Primary View)
Segment	Buyers (%)	Revenue ($M)	Avg Spend	Avg Units	Avg Sat	Intl %	Invest %	Loan %	Company %
Domestic Self-Funded Home	681 (34.1%)	$873.96M	$1.28M	3.69	3.06	0.0%	0.0%	0.0%	4.7%
Domestic Investors	470 (23.5%)	$587.40M	$1.25M	3.65	3.04	0.0%	100.0%	37.7%	5.7%
International Buyers	462 (23.1%)	$567.72M	$1.23M	3.57	3.02	100.0%	31.4%	37.2%	5.0%
Domestic Loan-Backed Home	387 (19.4%)	$491.67M	$1.27M	3.69	2.97	0.0%	0.0%	100.0%	5.4%
B. Granular Sub-Segments — MinMaxScaler, k = 6 (`segment_mm6`, Highest Silhouette)
Sub-Segment	Buyers (%)	Revenue ($M)	Avg Spend	Avg Units	Avg Sat	Office %	Company %
Domestic Self-Funded Home	681 (34.1%)	$873.96M	$1.28M	3.69	3.06	14.6%	4.7%
Domestic Loan-Backed Home	387 (19.4%)	$491.67M	$1.27M	3.69	2.97	14.0%	5.4%
Domestic Self-Funded Investors	293 (14.6%)	$365.40M	$1.25M	3.68	2.97	15.7%	6.1%
Intl Self-Funded Buyers	290 (14.5%)	$354.36M	$1.22M	3.56	3.02	14.6%	3.4%
Domestic Loan-Backed Investors	177 (8.8%)	$222.00M	$1.25M	3.62	3.16	16.3%	5.1%
Intl Loan-Backed Buyers	172 (8.6%)	$213.36M	$1.24M	3.59	3.03	15.7%	7.6%
C. Behavioral Value Tiers — StandardScaler, k = 4 (`segment_std4`)
Behavioral Segment	Buyers (%)	Revenue ($M)	Avg Spend	Avg Units	Avg Unit Price	Avg Sat	Office %
Low-Satisfaction Core	701 (35.0%)	$826.16M	$1.18M	3.56	$332.2K	1.61	11.5%
High-Satisfaction Core	693 (34.6%)	$794.84M	$1.15M	3.66	$313.0K	4.18	9.5%
Premium / Office-Tilt Buyers	555 (27.8%)	$777.47M	$1.40M	3.43	$409.9K	3.35	25.9%
High-Volume Bulk Buyers	51 (2.6%)	$122.28M	$2.40M	7.29	$331.0K	3.49	13.9%
---
Key Analytical Findings & PRD Validation
PRD Hypothesis	Empirical ML Finding	Status
C1: Global Investors	`International Buyers` (462 buyers, $567.72M) are cleanly isolated at 100% non-USA, led by UK (95, $122.03M), Canada (85, $102.63M), Germany (56, $66.87M), and France (53, $64.90M).	Confirmed
C2: First-Time / Loan Buyers	Splits cleanly into `Domestic Loan-Backed Home` (387 buyers, 100% financed, $491.67M) and `Domestic Self-Funded Home` (681 buyers, $873.96M).	Refined
C3: Corporate Buyers	The 103 Companies (5.15%) behave nearly identically to 1,897 Individuals: avg spend $1.26M vs. $1.26M, median spend $1.21M vs. $1.22M, avg units 3.70 vs. 3.65, office share 14.9% vs. 14.9%, and satisfaction 3.07 vs. 3.03 — evenly distributed (4.7%–5.7%) across all `mm4` segments.	Important Finding
C4: Luxury / High-Value Investors	StandardScaler uncovers 51 High-Volume Bulk Buyers (IDs `C0004`–`C0199`, entirely within the `C0001`–`C0200` cohort) buying 7.29 units / $2.40M each (4.85% of total revenue from 2.55% of buyers), plus 555 Premium / Office-Tilt Buyers ($409.9K/unit, 25.9% office share).	Discovered
Additional Geographic & Channel Highlights
Domestic Concentration: The USA accounts for 1,538 buyers (76.9%) and $1.95B in sales. California alone contributes 633 buyers (41.16% of US clients) and $825.85M (32.76% of total company revenue), followed by Nevada ($183.12M), Colorado ($145.63M), Arizona ($133.61M), and Oregon ($122.16M).
Acquisition Channels: Website leads with 1,103 buyers (55.15%, $1,406.07M), followed by Agency with 705 buyers (35.25%, $876.66M), while Client Referrals represent only 192 buyers (9.60%, $238.02M) despite posting the highest average satisfaction (3.06/5).
---
Strategic Business Recommendations
Immediate Retention Recovery (`Low-Satisfaction Core` — 701 buyers, $826.16M / 32.77% of revenue): Deploy post-sale root-cause surveys, handover/maintenance audits, and proactive account-manager outreach targeting buyers rated 1–2/5.
VIP Whale Program (`High-Volume Bulk Buyers` — 51 buyers, $122.28M): Assign dedicated relationship managers, early access to new tower releases, and tiered multi-unit rebates.
Activate Client Referral Growth (currently 9.60% of volume): Target the 693 High-Satisfaction Core buyers (avg 4.18/5) with structured referral credits to diversify acquisition beyond Website (55.15%) and Agency (35.25%).
Tailored Financing & Cross-Border Desks: Offer mortgage pre-approval/rate-buydown partnerships for Domestic Loan-Backed Home (387) and Domestic Loan-Backed Investors (177), plus virtual 3D tours, FX support, and cross-border legal advisory for International Buyers (462).
Commercial Office Upsell: Market remaining 373 unsold Office units directly to the 555 Premium / Office-Tilt Buyers (25.9% office share, $409.9K/unit avg ticket).
---
Interactive Streamlit Dashboard (`app.py`)
Tab	Key Features & Visuals
1. Overview & Personas	Active model selector (`mm4` / `mm6` / `std4`), KPI cards, donut distribution chart, revenue bar chart, custom SVG persona cards with recommended actions, core behavioral drivers grouped bar chart
2. Investor & Behavior	Interactive 3D PCA Cluster Space (MinMax) / 2D PCA Space (Standard), Purpose × Financing × Revenue sunburst hierarchy, spend distribution boxplot, acquisition channel stacked bar chart, plus live monthly sales area chart and tower revenue breakdown from `properties.csv`
3. Geographic Analysis	Global buyer choropleth (10 countries), US state-level choropleth (15 states), Top 12 regions revenue ranking, Country × Segment heatmap matrix
4. Segment Insights & PRD	Full descriptive statistics matrix per segment, PRD Hypothesis vs. ML-Discovered Truth table, validated clustering benchmark table
5. Client Explorer & About	Single-client spotlight card lookup by `client_id`, project & dataset guide, searchable buyer directory with CSV export
Dynamic Sidebar Controls: Model switcher, Country, cascading Region selector, Acquisition Purpose, Client Type, Loan Applied, Referral Channel, and Buyer Age Range slider.
---
Repository Structure
```text
parcl-buyer-segmentation/
├── app.py                          # Interactive 5-tab Streamlit + Plotly BI dashboard
├── requirements.txt                # Python dependencies (plotly pinned <6.0.0)
├── buyer_segmentation_final.csv    # Cleaned, encoded & clustered master dataset (2,000 × 42)
├── properties.csv                  # Tower portfolio & transaction records (10,000 × 9)
└── README.md                       # Project documentation
```
---
How to Run Locally
```bash
# 1. Clone the repository
git clone https://github.com/shravanihibare56-dot/parcl-buyer-segmentation.git
cd parcl_buyer_segmentation

# 2. Install dependencies
pip install -r requirements.txt

# 3. Launch the Streamlit dashboard
streamlit run app.py
```
The application opens locally at `http://localhost:8501`.
Deploy on Streamlit Community Cloud
Sign in to share.streamlit.io with GitHub.
Click Create app and select:
Repository: `shravanihibare56-dot/parcl-buyer-segmentation`
Branch: `main`
Main file path: `app.py`
Click Deploy! — `requirements.txt` pins `plotly>=5.18.0,<6.0.0` for consistent chart rendering.
Deployed App URL: https://parclbuyersegmentation-egfujyavocmkyluzdepyqv.streamlit.app/
---
Tech Stack
Data Processing & ML: Python, Pandas, NumPy, Scikit-learn (MinMaxScaler, StandardScaler, K-Means, Ward Hierarchical Clustering, PCA, Silhouette Score, Adjusted Rand Index)
Visualization & Web App: Streamlit, Plotly Express, custom HTML/CSS & inline SVG components
Development Environment: Jupyter Notebook, Anaconda, GitHub, Streamlit Community Cloud
---
Author
Shravani Satish Hibare
Data Analyst Intern — Unified Mentor (Remote)
GitHub: github.com/shravanihibare56-dot
Built as part of the Unified Mentor × Parcl Co. Limited Real Estate Market Intelligence Capstone Project.
