# 📊 CommerceIQ
## AI-Powered Predictive Business Intelligence Platform

![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![MySQL](https://img.shields.io/badge/MySQL-4479A1?style=for-the-badge&logo=mysql&logoColor=white)
![Machine Learning](https://img.shields.io/badge/Machine_Learning-Scikit_Learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-2496ED?style=for-the-badge&logo=docker&logoColor=white)

CommerceIQ is an end-to-end AI-powered business intelligence platform that transforms historical e-commerce data into actionable business insights through interactive dashboards, predictive analytics, machine learning, time-series forecasting, multilingual natural language processing and generative AI.

The platform enables business users to explore sales performance, understand customer behavior, forecast demand, assess delivery risk, analyze customer sentiment and interact with an AI-powered business assistant.

---

## 📸 Dashboard Preview

![CommerceIQ Executive Dashboard](docs/images/executive-overview.png)

---

## 📌 Table of Contents

- [Project Overview](#project-overview)
- [Business Objectives](#business-objectives)
- [Key Features](#key-features)
- [Technology Stack](#technology-stack)
- [System Architecture](#system-architecture)
- [Dataset](#dataset)
- [Application Modules](#application-modules)
- [Machine Learning Models](#machine-learning-models)
- [Demand Forecasting](#demand-forecasting)
- [Sentiment Analysis](#sentiment-analysis)
- [AI Business Assistant](#ai-business-assistant)
- [Performance Optimization](#performance-optimization)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Testing](#testing)
- [Deployment](#deployment)
- [Future Enhancements](#future-enhancements)

---

## Project Overview

CommerceIQ integrates multiple disciplines of data science and business intelligence into a unified analytical platform.

The project covers the complete analytical lifecycle:

- Data collection and preparation
- Data cleaning and preprocessing
- SQL-based data analysis
- Exploratory data analysis
- Feature engineering
- Customer segmentation
- Machine learning
- Predictive analytics
- Time-series forecasting
- Natural language processing
- Generative AI integration
- Interactive dashboard development
- Automated testing
- Deployment preparation

The platform is built using the Brazilian E-Commerce Public Dataset by Olist and contains eight interactive application modules.

---

## Business Objectives

CommerceIQ addresses key business questions across sales, customer behavior, logistics and operational planning.

- How is the business performing over time?
- Which products and categories generate the highest revenue?
- Which customers contribute the most business value?
- What factors are associated with delivery delays?
- How much demand is expected over the forecast period?
- What are the major reasons for customer dissatisfaction?
- Which customer segments require retention strategies?
- How can AI help business users interpret analytical results?

---

## Key Features

| Feature | Description |
|---------|-------------|
| Executive Dashboard | Centralized business KPIs and performance monitoring |
| Sales Analytics | Revenue, product, seller and payment analysis |
| Customer Intelligence | RFM segmentation, retention and cohort analysis |
| Demand Forecasting | ARIMA-based weekly demand forecasting |
| Delivery Risk Prediction | Machine learning-based order risk assessment |
| Sentiment Analysis | Multilingual customer review classification |
| AI Business Assistant | Natural-language business questions with Groq integration |
| Model Evaluation | Model comparison, validation and performance monitoring |
| Interactive Filters | Date, state, category and status-based filtering |
| Batch Predictions | CSV-based delivery risk scoring |
| Data Export | Downloadable analytical and prediction results |
| Responsive UI | Desktop, tablet and mobile layouts |
| Automated Testing | Regression, integration and UI testing |
| Docker Support | Containerized deployment configuration |

---

## Technology Stack

### Programming and Data Processing

- Python
- SQL
- Pandas
- NumPy
- PyArrow

### Database and Data Engineering

- MySQL
- SQLAlchemy
- PyMySQL
- CSV-based analytical datasets

### Data Visualization

- Streamlit
- Plotly
- Matplotlib
- Seaborn

### Machine Learning

- Scikit-learn
- XGBoost
- Logistic Regression
- Random Forest
- Joblib

### Time-Series Forecasting

- Statsmodels
- ARIMA
- Moving Average
- Exponential Smoothing
- Naive Forecasting

### Natural Language Processing

- Hugging Face Transformers
- PyTorch
- XLM-RoBERTa
- SentencePiece
- Multilingual Sentiment Classification

### Generative AI

- Groq API
- Llama 3.3 70B
- Natural-language business intelligence
- Grounded analytical responses

### Development and Deployment

- Jupyter Notebook
- Git
- GitHub Actions
- Docker
- Docker Compose
- Python unittest
- Streamlit AppTest

---

## System Architecture

```mermaid
flowchart TD
    A[Olist E-Commerce Dataset] --> B[Data Cleaning and Preprocessing]

    B --> C[MySQL and SQL Analysis]
    B --> D[Cleaned Datasets]

    C --> E[Exploratory Data Analysis]
    D --> E

    E --> F[Feature Engineering]

    F --> G[Machine Learning Models]
    F --> H[ARIMA Forecasting]
    F --> I[Customer Segmentation]
    F --> J[Sentiment Analysis]

    G --> K[Saved Model Pipelines]
    H --> L[Processed Analytical Datasets]
    I --> L
    J --> L

    K --> M[CommerceIQ Streamlit Application]
    L --> M

    N[Multilingual NLP Model] --> M
    O[Groq API] --> M

    M --> P[Interactive Business Dashboards]
    M --> Q[Predictive Analytics]
    M --> R[AI Business Assistant]
```

### Architecture Highlights

- Modular Python application architecture.
- MySQL-based offline data preparation and analysis.
- Prepared analytical datasets for dashboard execution.
- Cached data loading and model initialization.
- Independent machine learning and NLP pipelines.
- Local analytical calculations with optional AI-generated commentary.
- Container-ready deployment architecture.

The Streamlit runtime operates using prepared analytical files and can run without an active MySQL server.

---

## Dataset

This project uses the **Brazilian E-Commerce Public Dataset by Olist**.

### Dataset Source

[Olist Brazilian E-Commerce Dataset — Kaggle](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce)

### Dataset Overview

| Metric | Value |
|--------|------:|
| Total Orders | 99,441 |
| Unique Customers | 96,096 |
| Product Sales Records | 112,650 |
| Segmented Customers | 93,358 |
| Customer Sentiment Prediction Rows | 40,950 |
| Customer Segments | 7 |
| Weekly Category Demand Records | 6,233 |
| Forecast Horizon | 12 Weeks |
| Total Product Revenue | R$13,591,643.70 |

**Historical period:** September 2016 – October 2018

### Original Datasets

- Customers
- Orders
- Order Items
- Order Payments
- Order Reviews
- Products
- Sellers
- Geolocation
- Product Category Translation

### Data Processing Workflow

1. Import raw datasets.
2. Identify missing values and duplicate records.
3. Standardize data types.
4. Clean and transform datasets.
5. Establish relationships between tables.
6. Perform exploratory data analysis.
7. Engineer machine learning features.
8. Generate analytical datasets.
9. Train and evaluate predictive models.
10. Integrate analytical outputs into Streamlit.

---

## Application Modules

### 1. Executive Overview

Provides a centralized view of historical business performance through interactive KPIs and visualizations.

#### Key Metrics

- Total Product Sales
- Total Orders
- Total Payments
- Average Order Value
- Total Customers
- Delivery Performance
- Monthly Sales Trends

#### Features

- Interactive date filters
- Geographic analysis
- Order status distribution
- Top-performing categories
- Customer sentiment overview
- Automated business insights

---

### 2. Sales Analytics

Provides detailed insights into revenue generation and commercial performance.

#### Analytical Sections

- Revenue Analysis
- Product and Category Analysis
- Seller Performance
- Payment Analysis
- Freight and Logistics

#### Features

- Monthly revenue trends
- Revenue growth analysis
- Top-selling products
- Category contribution
- Seller rankings
- Payment method distribution
- Geographic sales performance
- Freight cost analysis
- Weekday purchasing patterns

---

### 3. Customer Intelligence

Analyzes customer purchasing behavior and identifies valuable customer segments.

#### RFM Analysis

RFM stands for:

- **Recency:** How recently a customer made a purchase.
- **Frequency:** How frequently a customer makes purchases.
- **Monetary:** How much a customer spends.

#### Features

- Customer segmentation
- RFM analysis
- Repeat purchase behavior
- Customer spending analysis
- Customer retention
- Geographic distribution
- Cohort analysis
- Customer value insights

The existing customer segmentation approach uses rule-based RFM analysis.

---

### 4. Demand Forecasting

Provides historical demand analysis and future demand estimates using statistical time-series forecasting.

#### Features

- Weekly demand analysis
- Historical demand trends
- Moving averages
- Twelve-week demand forecasting
- Category-level historical demand
- Forecast performance evaluation
- Actual versus predicted demand
- Expected demand growth

#### Selected Model

**ARIMA(2,1,1)**

The application displays previously generated forecasts and evaluation results.

---

### 5. Delivery Risk Prediction

Uses trained machine learning pipelines to estimate the risk of delayed order delivery.

#### Features

- Single-order prediction
- Batch CSV prediction
- Model selection
- Adjustable classification threshold
- Input validation
- Risk score generation
- Historical delivery analysis
- Feature importance
- Downloadable prediction results

#### Machine Learning Models

- Logistic Regression
- Random Forest
- XGBoost

The prediction system uses 21 approval-time features.

#### Example Features

- Approval hour
- Approval day of week
- Purchase-to-approval duration
- Item count
- Unique product count
- Unique seller count
- Total product price
- Freight value
- Product weight
- Product volume
- Customer state
- Seller location characteristics

The machine learning target identifies orders delivered more than three calendar days after the estimated delivery date.

---

### 6. Customer Sentiment Analysis

Uses multilingual natural language processing to analyze customer feedback and satisfaction.

#### Features

- Sentiment distribution
- Positive review analysis
- Negative review analysis
- Neutral review analysis
- Customer complaints
- Negative feedback keywords
- Review explorer
- Live multilingual sentiment prediction
- Confidence scores
- Review export

#### Pretrained NLP Model

```text
cardiffnlp/twitter-xlm-roberta-base-sentiment
```

#### Technologies

- Hugging Face Transformers
- PyTorch
- XLM-RoBERTa
- SentencePiece

The application supports live CPU-based sentiment classification using pretrained model weights.

---

### 7. Model Performance & Evaluation

Provides transparent evaluation of predictive models and analytical methodologies.

#### Evaluation Metrics

- Accuracy
- Precision
- Recall
- F1 Score
- ROC-AUC
- Average Precision
- Confusion Matrix
- MAE
- RMSE
- MAPE

#### Features

- Model inventory
- Classification model comparison
- ROC curves
- Precision-recall curves
- Feature importance
- Forecast model comparison
- Model limitations
- Model governance

The evaluation module distinguishes validation results from held-out test results and documents limitations associated with each model.

---

### 8. AI Business Insights

An AI-powered conversational interface that enables users to explore business data using natural language.

#### Features

- Natural-language business questions
- Automated business insights
- Context-aware analytical responses
- AI-generated qualitative explanations
- Dynamic chart generation
- Suggested questions
- Follow-up questions
- Conversation history
- Downloadable conversation summaries
- Local fallback functionality

#### Example Questions

- What is our total revenue?
- Which product categories generate the highest sales?
- Which states have the highest delivery delays?
- What is our repeat customer rate?
- Which customer segments need attention?
- What is the expected demand for the next 12 weeks?
- What are the major customer complaints?
- Which delivery risk model performs best?
- How can we improve business performance?

#### AI Architecture

```mermaid
flowchart LR
    A[User Question] --> B[Intent Classification]
    B --> C[Local Analytics Engine]
    C --> D[Verified Business Metrics]
    D --> E[Groq API]
    E --> F[Qualitative AI Commentary]
    D --> G[Final Response]
    F --> G
    G --> H[Charts and Business Insights]
```

Business metrics are calculated locally using predefined analytical functions.

The Groq API provides optional qualitative explanations based on verified aggregate information.

Raw customer reviews, customer identifiers and original user questions are excluded from provider payloads.

---

## Machine Learning Models

### Delivery Delay Prediction

Three machine learning algorithms were trained and evaluated.

| Algorithm | Model Type | Status |
|-----------|------------|--------|
| Logistic Regression | Linear Classification | Trained and Evaluated |
| Random Forest | Ensemble Learning | Trained and Evaluated |
| XGBoost | Gradient Boosting | Trained and Evaluated |

### Best Broad-Ranking Model

**Logistic Regression**

| Evaluation Metric | Final Test Result |
|-------------------|------------------:|
| ROC-AUC | 0.5765 |
| Average Precision | 0.0400 |

### Model Evaluation Considerations

The delivery prediction problem presents several real-world challenges:

- Class imbalance
- Distribution changes
- Limited predictive information at approval time
- Low precision at operational alert thresholds
- Probability calibration limitations

The models demonstrate exploratory predictive capability. Further evaluation using representative current data is required before operational deployment.

Detailed evaluation results are available in the following report.

[Delivery Delay Model Evaluation](reports/delivery_delay_model_evaluation.md)

---

## Demand Forecasting

Multiple forecasting approaches were evaluated during model development.

- ARIMA
- Moving Average
- Naive Forecasting
- Seasonal Naive Forecasting
- Holt Linear Trend
- Holt Damped Trend

### Selected Forecasting Model

```text
ARIMA(2,1,1)
```

### Forecast Evaluation Results

| Metric | Validation | Test |
|--------|-----------:|-----:|
| MAE | 191.82 | 285.10 |
| RMSE | 274.63 | 355.11 |
| MAPE | 11.71% | 18.16% |

### Forecast Details

- Forecast frequency: Weekly
- Forecast horizon: 12 weeks
- Forecast target: Number of items ordered
- Forecast period: 27 August 2018 – 12 November 2018

The forecasting module demonstrates historical predictive analysis using the available Olist dataset.

---

## Sentiment Analysis

Historical customer review sentiment was analyzed using multilingual NLP.

### Sentiment Distribution

| Sentiment | Review Prediction Rows | Percentage |
|-----------|-----------------------:|-----------:|
| 🟢 Positive | 21,493 | 52.49% |
| 🟡 Neutral | 9,588 | 23.41% |
| 🔴 Negative | 9,869 | 24.10% |
| **Total** | **40,950** | **100%** |

The historical dashboard deduplicates review identifiers when calculating review-level metrics.

### Live NLP Inference

The application allows users to enter customer feedback and receive:

- Predicted sentiment
- Positive confidence score
- Negative confidence score
- Neutral confidence score
- Token count
- Input truncation information

Independent evaluation on representative e-commerce reviews is still required to establish domain-specific classification accuracy.

---

## AI Business Assistant

CommerceIQ integrates the Groq API to enhance business intelligence through generative AI.

### Default Language Model

```text
llama-3.3-70b-versatile
```

### Key Capabilities

- Business performance explanations
- Revenue insights
- Customer retention analysis
- Product category insights
- Delivery performance interpretation
- Customer sentiment summaries
- Demand forecast interpretation
- Business recommendations

### Reliability and Privacy

- Local metric calculations
- Grounded analytical responses
- Restricted analytical question handling
- API timeout management
- Local fallback responses
- Aggregate-only provider context
- No arbitrary SQL execution
- No arbitrary Python execution

---

## Performance Optimization

CommerceIQ includes several application-level performance optimizations.

- Lazy dataset loading
- Streamlit data caching
- Model resource caching
- File-based cache invalidation
- Conditional chart rendering
- Independent Streamlit fragments
- Optimized customer aggregation
- Optimized identifier matching
- Batch prediction processing
- Lazy NLP model initialization

### Performance Benchmark

The following results represent local Streamlit warm rerun measurements before and after optimization.

| Application Page | Before | After |
|------------------|-------:|------:|
| Executive Overview | 6.58s | 1.15s |
| Sales Analytics | 15.85s | 2.11s |
| Customer Intelligence | 25.56s | 1.71s |
| Demand Forecasting | 0.97s | 0.16s |
| Delivery Risk Prediction | 1.65s | 0.88s |
| Customer Sentiment | 8.12s | 1.84s |
| Model Performance | 3.16s | 0.03s |
| AI Business Insights | 0.15s | 0.06s |

These measurements exclude browser rendering, external API latency and concurrent users. Additional analytical sections load when their corresponding tabs are selected.

[View Performance Report](reports/performance.md)

---

## Project Structure

```text
CommerceIQ/
│
├── app.py
├── deploy.py
├── README.md
├── BASELINE.md
├── DEPLOYMENT.md
├── requirements.txt
├── requirements-training.txt
├── requirements-windows.lock
├── Dockerfile
├── compose.yaml
├── .dockerignore
├── .gitignore
│
├── .streamlit/
│   └── config.toml
│
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── sales_analytics.py
│   ├── customer_intelligence.py
│   ├── demand_forecasting.py
│   ├── delivery_risk_prediction.py
│   ├── customer_sentiment.py
│   ├── sentiment_engine.py
│   ├── model_performance.py
│   ├── ai_business_insights.py
│   ├── ai_engine.py
│   ├── workspace.py
│   └── workspace.css
│
├── data/                         # Local artifacts
│   ├── raw/
│   ├── cleaned/
│   └── processed/
│
├── models/                       # Local trained pipelines
│   ├── delivery_delay_logistic_baseline.joblib
│   ├── delivery_delay_random_forest.joblib
│   └── delivery_delay_xgboost.joblib
│
├── docs/
│   └── images/
│       └── executive-overview.png
│
├── reports/
│   ├── delivery_delay_model_evaluation.md
│   ├── performance.md
│   └── quality-checks.md
│
├── tests/
│   ├── artifacts.sha256
│   ├── test_baseline.py
│   ├── test_performance.py
│   ├── test_reliability.py
│   ├── test_saved_pipelines.py
│   ├── test_deployment.py
│   ├── benchmark_pages.py
│   ├── staging_checks.py
│   └── ui_checks.py
│
└── .github/
    └── workflows/
        ├── offline-checks.yml
        └── container-check.yml
```

Datasets, trained model binaries, private configuration, local virtual environments and unreviewed notebooks are excluded from the public repository.

---

## Installation

### Prerequisites

- Python 3.11
- Git
- pip
- Prepared analytical datasets
- Trusted trained model artifacts
- Internet access for initial dependency installation
- Groq API key for optional generative AI functionality

### Step 1: Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/CommerceIQ.git
cd CommerceIQ
```

### Step 2: Create a Virtual Environment

#### Windows PowerShell

```powershell
python -m venv "$HOME\ciq311"
& "$HOME\ciq311\Scripts\Activate.ps1"
```

#### Linux / macOS

```bash
python3.11 -m venv venv
source venv/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

For the tested Windows x86-64 dependency versions:

```bash
pip install -r requirements-windows.lock
```

Verify dependency compatibility:

```bash
pip check
```

### Step 4: Prepare Data and Models

Restore the required trusted artifacts into the following directories:

```text
data/cleaned/
data/processed/
models/
```

The required file paths and checksums are documented in:

[Artifact Manifest](tests/artifacts.sha256)

A source-only repository checkout supports synthetic regression tests. Full dashboard functionality requires the prepared analytical datasets and model artifacts.

### Step 5: Configure Groq API

Create a private configuration file:

```text
.streamlit/secrets.toml
```

Add the following configuration using your own API key:

```toml
GROQ_API_KEY = "YOUR_GROQ_API_KEY"
GROQ_MODEL = "llama-3.3-70b-versatile"
```

Alternatively, configure the corresponding environment variables.

Never commit API credentials to GitHub.

The application supports local analytical answers when Groq is unavailable.

### Step 6: Run the Application

```bash
streamlit run app.py
```

Open your browser:

```text
http://localhost:8501
```

---

## Testing

CommerceIQ includes automated regression, integration, reliability and user interface tests.

### Testing Results

| Test Category | Passed |
|---------------|-------:|
| Baseline Regression Tests | 12 |
| Performance Tests | 5 |
| Reliability Tests | 19 |
| ML Pipeline Integration Tests | 1 |
| Deployment Tests | 4 |
| Streamlit UI Scenarios | 6 |
| **Total** | **47** |

### Additional Verification

- Eight application pages
- Twenty-three secondary analytical tabs
- Responsive dashboard layouts
- API timeout handling
- Invalid input validation
- Model prediction consistency
- Dataset integrity
- NLP failure and recovery
- Chat session isolation
- Forecast accuracy calculations

### Run Source-Only Tests

```bash
python -m unittest discover -s tests -v -k OfflineLogic -k PerformanceContracts -k test_reliability -k DeploymentChecks
```

These 34 tests can run without private datasets, trained model files or API credentials.

### Run Full Regression Tests

```bash
python -m unittest discover -s tests -v
```

### Run UI Tests

```bash
python tests/ui_checks.py
```

### Run Performance Benchmarks

```bash
python tests/benchmark_pages.py
```

[View Quality Assurance Report](reports/quality-checks.md)

---

## Deployment

CommerceIQ includes Docker-based deployment configuration and a verified local staging workflow.

### Deployment Features

- Dockerfile
- Docker Compose
- Python dependency management
- Non-root container configuration
- Read-only artifact mounts
- Application health checks
- Offline NLP model support
- SHA-256 artifact verification
- GitHub Actions workflows
- Runtime environment configuration

### Prepare the Deployment Bundle

From a trusted local working copy containing the required artifacts and cached NLP model:

```bash
python deploy.py prepare .cache/phase5/stage --staging
```

Verify the deployment bundle:

```bash
python deploy.py check .cache/phase5/stage
```

### Docker Deployment

```bash
docker compose build
docker compose up -d
```

### Check Application Health

```bash
docker compose exec commerceiq python deploy.py health
```

### Deployment Status

| Component | Status |
|-----------|--------|
| Local Application | ✅ Verified |
| Clean Python Environment | ✅ Verified |
| Dependency Installation | ✅ Verified |
| Offline NLP Inference | ✅ Verified |
| Application Health Check | ✅ Verified |
| Docker Configuration | ✅ Prepared |
| GitHub Actions Configuration | ✅ Prepared |
| Linux Container Execution | ⏳ Pending Verification |
| Public Cloud Deployment | ⏳ Pending |

[View Complete Deployment Guide](DEPLOYMENT.md)

---

## Business Value

CommerceIQ demonstrates how analytical and predictive technologies can support business decision-making.

### Sales and Revenue

- Identify high-performing product categories.
- Evaluate geographic revenue opportunities.
- Monitor historical sales growth.
- Understand payment behavior.

### Customer Management

- Identify high-value customers.
- Evaluate customer retention.
- Understand repeat purchase behavior.
- Support targeted marketing strategies.

### Supply Chain and Logistics

- Identify delivery risk patterns.
- Analyze freight expenses.
- Evaluate historical delivery performance.
- Support demand planning.

### Customer Experience

- Analyze customer satisfaction.
- Identify recurring complaints.
- Explore negative feedback.
- Support customer service improvements.

### AI-Assisted Decision-Making

- Simplify access to business metrics.
- Generate contextual business explanations.
- Enable natural-language analytical queries.
- Support data-driven decision-making.

---

## Project Limitations

- The underlying Olist dataset represents historical business activity.
- Demand forecasts require refreshed data for current operational use.
- Delivery risk models require further validation and calibration.
- Sentiment confidence scores require independent domain-specific evaluation.
- The dashboard currently uses prepared data artifacts.
- Public cloud deployment and concurrent-user testing remain pending.
- Generative AI commentary should be reviewed alongside verified analytical results.

---

## Future Enhancements

- [ ] Real-time MySQL integration
- [ ] Automated ETL pipelines
- [ ] Scheduled data refresh
- [ ] Automated model retraining
- [ ] Customer churn prediction
- [ ] Customer lifetime value prediction
- [ ] Product recommendation system
- [ ] Advanced inventory optimization
- [ ] Forecast confidence intervals
- [ ] Model drift monitoring
- [ ] Role-based authentication
- [ ] Automated PDF business reports
- [ ] Power BI integration
- [ ] Cloud deployment
- [ ] Mobile dashboard enhancements

---

## Skills Demonstrated

This project demonstrates practical experience in:

- Data Analytics
- Data Science
- Business Intelligence
- SQL and Database Management
- Data Cleaning
- Exploratory Data Analysis
- Statistical Analysis
- Feature Engineering
- Machine Learning
- Predictive Analytics
- Time-Series Forecasting
- Customer Segmentation
- Natural Language Processing
- Generative AI
- Large Language Model Integration
- Data Visualization
- Dashboard Development
- Software Testing
- Performance Optimization
- Docker Containerization
- Deployment Engineering
- Git and Version Control

---

## Documentation

| Document | Description |
|----------|-------------|
| [Baseline Documentation](BASELINE.md) | Original application baseline and recovery |
| [Model Evaluation](reports/delivery_delay_model_evaluation.md) | Machine learning evaluation results |
| [Performance Report](reports/performance.md) | Application performance benchmarks |
| [Quality Assurance](reports/quality-checks.md) | Testing and reliability documentation |
| [Deployment Guide](DEPLOYMENT.md) | Deployment setup and operational instructions |

---

## Acknowledgements

- [Olist](https://olist.com/) — Brazilian e-commerce dataset
- [Kaggle](https://www.kaggle.com/) — Dataset hosting
- [Streamlit](https://streamlit.io/) — Interactive application framework
- [Plotly](https://plotly.com/) — Interactive visualizations
- [Scikit-learn](https://scikit-learn.org/) — Machine learning
- [Hugging Face](https://huggingface.co/) — Pretrained NLP models
- [Cardiff NLP](https://huggingface.co/cardiffnlp/twitter-xlm-roberta-base-sentiment) — Multilingual sentiment model
- [Groq](https://groq.com/) — Generative AI inference
- [PyTorch](https://pytorch.org/) — Deep learning framework

Dataset and pretrained model usage remain subject to their respective licenses and terms.

---

## Author

Om Bhatkule

Data Analyst | Data Scientist | Machine Learning | AI & Business Intelligence


## ⭐ Support

If you find this project useful or interesting, consider giving it a star on GitHub.

Feedback, suggestions and contributions are welcome.

---

**CommerceIQ — Transforming E-Commerce Data into Predictive Business Intelligence.**
