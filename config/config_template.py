"""
Configuration template for Stock Market Sentiment Analysis project.
Copy this file to config.py and add your actual API keys.
"""

# API Keys - Replace with your actual keys
ALPHA_VANTAGE_API_KEY = "your_alpha_vantage_api_key_here"
TWITTER_BEARER_TOKEN = "your_twitter_bearer_token_here"
REDDIT_CLIENT_ID = "your_reddit_client_id_here"
REDDIT_CLIENT_SECRET = "your_reddit_client_secret_here"
REDDIT_USER_AGENT = "StockSentimentBot/1.0"

# Database Configuration
DATABASE_URL = "sqlite:///data/stock_sentiment.db"
REDIS_URL = "redis://localhost:6379"

# Data Collection Settings
STOCKS_TO_TRACK = ["AAPL", "GOOGL", "MSFT", "TSLA", "AMZN", "NVDA"]
NEWS_SOURCES = [
    "reuters.com",
    "bloomberg.com", 
    "marketwatch.com",
    "cnbc.com"
]

# Model Configuration
SENTIMENT_MODEL = "ProsusAI/finbert"  # Pre-trained financial BERT model
PRICE_PREDICTION_WINDOW = 30  # Days to predict ahead
TRAINING_WINDOW = 252  # Trading days for training (1 year)

# Dashboard Settings
REFRESH_INTERVAL = 300  # Seconds between data updates
MAX_TWEETS_PER_STOCK = 100
MAX_NEWS_ARTICLES = 50
