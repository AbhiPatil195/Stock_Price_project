# Real-Time Stock Market Sentiment Analysis & Price Prediction

A comprehensive data science project that combines Natural Language Processing (NLP) and Time Series Forecasting to predict stock prices based on market sentiment from news and social media.

## Project Overview

This project analyzes real-time sentiment from financial news, Twitter, and Reddit to predict stock price movements. It demonstrates the integration of multiple data sources, advanced NLP techniques, and time series modeling to create actionable investment insights.

## Key Features

- **Real-time Data Collection**: Automated scraping of financial news and social media
- **Sentiment Analysis**: Advanced NLP models to extract market sentiment
- **Price Prediction**: LSTM and Transformer models for stock price forecasting
- **Interactive Dashboard**: Real-time visualization of sentiment trends and predictions
- **API Integration**: RESTful API for accessing predictions and sentiment scores
- **Backtesting Framework**: Historical performance evaluation

## Tech Stack

### Data Collection & Processing
- **APIs**: Twitter API v2, Reddit API, Alpha Vantage, Yahoo Finance
- **Web Scraping**: BeautifulSoup, Selenium
- **Data Storage**: SQLite/PostgreSQL, Redis for caching

### Machine Learning & NLP
- **NLP**: NLTK, spaCy, Transformers (BERT, RoBERTa)
- **ML Libraries**: scikit-learn, TensorFlow, PyTorch
- **Time Series**: Prophet, ARIMA, LSTM networks
- **Feature Engineering**: Technical indicators, sentiment scores

### Deployment & Visualization
- **Dashboard**: Streamlit with real-time updates
- **API**: FastAPI for model serving
- **Visualization**: Plotly, Matplotlib, Seaborn
- **Deployment**: Docker, Heroku/AWS

## Project Architecture

```
├── data/
│   ├── raw/                 # Raw data from APIs and scraping
│   ├── processed/           # Cleaned and preprocessed data
│   └── models/              # Trained model artifacts
├── src/
│   ├── data_collection/     # API clients and web scrapers
│   ├── preprocessing/       # Data cleaning and feature engineering
│   ├── sentiment_analysis/  # NLP models and sentiment scoring
│   ├── price_prediction/    # Time series and ML models
│   ├── backtesting/         # Strategy evaluation framework
│   └── api/                 # FastAPI application
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_sentiment_analysis.ipynb
│   ├── 03_price_modeling.ipynb
│   └── 04_backtesting.ipynb
├── dashboard/               # Streamlit dashboard
├── config/                  # Configuration files
├── tests/                   # Unit tests
├── requirements.txt
├── docker-compose.yml
└── README.md
```

## Data Sources

1. **Financial News**: Reuters, Bloomberg, MarketWatch APIs
2. **Social Media**: Twitter, Reddit (r/investing, r/stocks)
3. **Stock Data**: Alpha Vantage, Yahoo Finance
4. **Economic Indicators**: FRED API

## Models Implemented

### Sentiment Analysis
- **VADER Sentiment**: Rule-based sentiment analysis
- **BERT-FinBERT**: Pre-trained financial domain model
- **Custom LSTM**: Trained on financial text data

### Price Prediction
- **ARIMA**: Traditional time series modeling
- **LSTM Networks**: Deep learning for sequential data
- **Prophet**: Facebook's forecasting tool
- **Ensemble Methods**: Combining multiple models

## Key Metrics

- **Sentiment Accuracy**: F1-score on labeled financial sentiment data
- **Price Prediction**: RMSE, MAE, directional accuracy
- **Trading Performance**: Sharpe ratio, maximum drawdown
- **Real-time Performance**: API response time, data freshness

## Getting Started

1. **Clone and Setup**
   ```bash
   git clone <repository>
   cd stock-sentiment-prediction
   pip install -r requirements.txt
   ```

2. **API Keys Setup**
   ```bash
   cp config/config_template.py config/config.py
   # Add your API keys to config.py
   ```

3. **Data Collection**
   ```bash
   python src/data_collection/collect_data.py
   ```

4. **Model Training**
   ```bash
   python src/sentiment_analysis/train_sentiment_model.py
   python src/price_prediction/train_price_model.py
   ```

5. **Launch Dashboard**
   ```bash
   streamlit run dashboard/app.py
   ```

## Resume Highlights

This project demonstrates:
- **Advanced NLP**: Sentiment analysis with transformer models
- **Time Series Forecasting**: Multiple modeling approaches
- **Real-time Systems**: Data streaming and live predictions
- **Full-stack Development**: API, dashboard, and deployment
- **Financial Domain Knowledge**: Understanding of market dynamics
- **MLOps**: Model versioning, monitoring, and deployment

## Future Enhancements

- Integration with more data sources (earnings calls, SEC filings)
- Advanced ensemble methods and meta-learning
- Real-time trading bot implementation
- Multi-asset portfolio optimization
- Explainable AI for prediction interpretability

## Contributing

This project is designed for portfolio demonstration. Feel free to fork and extend with additional features or improvements.
