"""
Stock data collection module using yfinance and Alpha Vantage APIs.
"""

import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import requests
from typing import List, Dict, Optional
import time
from loguru import logger
import sys
import os

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

try:
    from config.config import ALPHA_VANTAGE_API_KEY, STOCKS_TO_TRACK
except ImportError:
    logger.warning("Config file not found. Using default values.")
    ALPHA_VANTAGE_API_KEY = "demo"
    STOCKS_TO_TRACK = ["AAPL", "GOOGL", "MSFT", "TSLA", "AMZN"]

class StockDataCollector:
    """Collects stock price data and technical indicators."""
    
    def __init__(self, api_key: str = ALPHA_VANTAGE_API_KEY):
        self.api_key = api_key
        self.base_url = "https://www.alphavantage.co/query"
        
    def get_stock_data(self, symbol: str, period: str = "1y") -> pd.DataFrame:
        """
        Get historical stock data using yfinance.
        
        Args:
            symbol: Stock symbol (e.g., 'AAPL')
            period: Time period ('1d', '5d', '1mo', '3mo', '6mo', '1y', '2y', '5y', '10y', 'ytd', 'max')
            
        Returns:
            DataFrame with OHLCV data and additional columns
        """
        try:
            ticker = yf.Ticker(symbol)
            data = ticker.history(period=period)
            
            if data.empty:
                logger.error(f"No data found for symbol {symbol}")
                return pd.DataFrame()
            
            # Add technical indicators
            data = self._add_technical_indicators(data)
            data['Symbol'] = symbol
            
            logger.info(f"Successfully collected {len(data)} records for {symbol}")
            return data
            
        except Exception as e:
            logger.error(f"Error collecting data for {symbol}: {str(e)}")
            return pd.DataFrame()
    
    def get_intraday_data(self, symbol: str, interval: str = "5min") -> pd.DataFrame:
        """
        Get intraday stock data using Alpha Vantage API.
        
        Args:
            symbol: Stock symbol
            interval: Time interval ('1min', '5min', '15min', '30min', '60min')
            
        Returns:
            DataFrame with intraday OHLCV data
        """
        params = {
            'function': 'TIME_SERIES_INTRADAY',
            'symbol': symbol,
            'interval': interval,
            'apikey': self.api_key,
            'outputsize': 'full'
        }
        
        try:
            response = requests.get(self.base_url, params=params)
            data = response.json()
            
            if 'Error Message' in data:
                logger.error(f"API Error: {data['Error Message']}")
                return pd.DataFrame()
            
            if 'Note' in data:
                logger.warning(f"API Note: {data['Note']}")
                return pd.DataFrame()
            
            # Parse the time series data
            time_series_key = f'Time Series ({interval})'
            if time_series_key not in data:
                logger.error(f"No time series data found for {symbol}")
                return pd.DataFrame()
            
            df = pd.DataFrame.from_dict(data[time_series_key], orient='index')
            df.index = pd.to_datetime(df.index)
            df = df.sort_index()
            
            # Rename columns
            df.columns = ['Open', 'High', 'Low', 'Close', 'Volume']
            df = df.astype(float)
            df['Symbol'] = symbol
            
            logger.info(f"Successfully collected {len(df)} intraday records for {symbol}")
            return df
            
        except Exception as e:
            logger.error(f"Error collecting intraday data for {symbol}: {str(e)}")
            return pd.DataFrame()
    
    def _add_technical_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add technical indicators to the dataframe."""
        try:
            # Simple Moving Averages
            df['SMA_20'] = df['Close'].rolling(window=20).mean()
            df['SMA_50'] = df['Close'].rolling(window=50).mean()
            
            # Exponential Moving Averages
            df['EMA_12'] = df['Close'].ewm(span=12).mean()
            df['EMA_26'] = df['Close'].ewm(span=26).mean()
            
            # MACD
            df['MACD'] = df['EMA_12'] - df['EMA_26']
            df['MACD_Signal'] = df['MACD'].ewm(span=9).mean()
            
            # RSI
            delta = df['Close'].diff()
            gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
            loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
            rs = gain / loss
            df['RSI'] = 100 - (100 / (1 + rs))
            
            # Bollinger Bands
            df['BB_Middle'] = df['Close'].rolling(window=20).mean()
            bb_std = df['Close'].rolling(window=20).std()
            df['BB_Upper'] = df['BB_Middle'] + (bb_std * 2)
            df['BB_Lower'] = df['BB_Middle'] - (bb_std * 2)
            
            # Volume indicators
            df['Volume_SMA'] = df['Volume'].rolling(window=20).mean()
            df['Volume_Ratio'] = df['Volume'] / df['Volume_SMA']
            
            # Price change indicators
            df['Price_Change'] = df['Close'].pct_change()
            df['Price_Change_5d'] = df['Close'].pct_change(periods=5)
            df['Volatility'] = df['Price_Change'].rolling(window=20).std()
            
            return df
            
        except Exception as e:
            logger.error(f"Error adding technical indicators: {str(e)}")
            return df
    
    def collect_multiple_stocks(self, symbols: List[str], period: str = "1y") -> Dict[str, pd.DataFrame]:
        """
        Collect data for multiple stocks.
        
        Args:
            symbols: List of stock symbols
            period: Time period
            
        Returns:
            Dictionary with symbol as key and DataFrame as value
        """
        stock_data = {}
        
        for symbol in symbols:
            logger.info(f"Collecting data for {symbol}")
            data = self.get_stock_data(symbol, period)
            if not data.empty:
                stock_data[symbol] = data
            
            # Add delay to avoid rate limiting
            time.sleep(1)
        
        logger.info(f"Successfully collected data for {len(stock_data)} stocks")
        return stock_data
    
    def get_company_info(self, symbol: str) -> Dict:
        """Get company information for a stock symbol."""
        try:
            ticker = yf.Ticker(symbol)
            info = ticker.info
            
            # Extract relevant information
            company_info = {
                'symbol': symbol,
                'name': info.get('longName', ''),
                'sector': info.get('sector', ''),
                'industry': info.get('industry', ''),
                'market_cap': info.get('marketCap', 0),
                'employees': info.get('fullTimeEmployees', 0),
                'description': info.get('longBusinessSummary', '')
            }
            
            return company_info
            
        except Exception as e:
            logger.error(f"Error getting company info for {symbol}: {str(e)}")
            return {}

def main():
    """Test the stock data collector."""
    collector = StockDataCollector()
    
    # Test with a single stock
    print("Testing single stock data collection...")
    aapl_data = collector.get_stock_data("AAPL", "3mo")
    print(f"AAPL data shape: {aapl_data.shape}")
    print(aapl_data.head())
    
    # Test company info
    print("\nTesting company info...")
    company_info = collector.get_company_info("AAPL")
    print(f"Company: {company_info.get('name', 'N/A')}")
    print(f"Sector: {company_info.get('sector', 'N/A')}")

if __name__ == "__main__":
    main()
