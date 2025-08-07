"""
Streamlit dashboard for Real-Time Stock Market Sentiment Analysis & Price Prediction.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from datetime import datetime, timedelta
import sys
import os
import time

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

# Import our modules
try:
    from src.data_collection.stock_data_collector import StockDataCollector
    from src.sentiment_analysis.sentiment_analyzer import SentimentAnalyzer
    from src.price_prediction.price_predictor import PricePredictor
except ImportError as e:
    st.error(f"Error importing modules: {e}")
    st.stop()

# Page configuration
st.set_page_config(
    page_title="Stock Market Sentiment & Price Prediction",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    .sentiment-positive {
        color: #28a745;
        font-weight: bold;
    }
    .sentiment-negative {
        color: #dc3545;
        font-weight: bold;
    }
    .sentiment-neutral {
        color: #6c757d;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'stock_data' not in st.session_state:
    st.session_state.stock_data = {}
if 'sentiment_data' not in st.session_state:
    st.session_state.sentiment_data = {}
if 'predictions' not in st.session_state:
    st.session_state.predictions = {}

@st.cache_data(ttl=300)  # Cache for 5 minutes
def load_stock_data(symbol, period):
    """Load stock data with caching."""
    collector = StockDataCollector()
    return collector.get_stock_data(symbol, period)

@st.cache_resource
def load_sentiment_analyzer():
    """Load sentiment analyzer with caching."""
    return SentimentAnalyzer(use_finbert=False)  # Set to True if you have internet connection

@st.cache_resource
def load_price_predictor():
    """Load price predictor with caching."""
    return PricePredictor(sequence_length=60, prediction_days=5)

def create_price_chart(df, symbol):
    """Create interactive price chart with technical indicators."""
    fig = make_subplots(
        rows=3, cols=1,
        shared_xaxis=True,
        vertical_spacing=0.05,
        subplot_titles=(f'{symbol} Stock Price', 'Volume', 'Technical Indicators'),
        row_heights=[0.6, 0.2, 0.2]
    )
    
    # Candlestick chart
    fig.add_trace(
        go.Candlestick(
            x=df.index,
            open=df['Open'],
            high=df['High'],
            low=df['Low'],
            close=df['Close'],
            name='Price'
        ),
        row=1, col=1
    )
    
    # Moving averages
    if 'SMA_20' in df.columns:
        fig.add_trace(
            go.Scatter(
                x=df.index,
                y=df['SMA_20'],
                mode='lines',
                name='SMA 20',
                line=dict(color='orange', width=1)
            ),
            row=1, col=1
        )
    
    if 'SMA_50' in df.columns:
        fig.add_trace(
            go.Scatter(
                x=df.index,
                y=df['SMA_50'],
                mode='lines',
                name='SMA 50',
                line=dict(color='red', width=1)
            ),
            row=1, col=1
        )
    
    # Volume
    fig.add_trace(
        go.Bar(
            x=df.index,
            y=df['Volume'],
            name='Volume',
            marker_color='lightblue'
        ),
        row=2, col=1
    )
    
    # RSI
    if 'RSI' in df.columns:
        fig.add_trace(
            go.Scatter(
                x=df.index,
                y=df['RSI'],
                mode='lines',
                name='RSI',
                line=dict(color='purple')
            ),
            row=3, col=1
        )
        
        # RSI overbought/oversold lines
        fig.add_hline(y=70, line_dash="dash", line_color="red", row=3, col=1)
        fig.add_hline(y=30, line_dash="dash", line_color="green", row=3, col=1)
    
    fig.update_layout(
        title=f'{symbol} Stock Analysis',
        xaxis_rangeslider_visible=False,
        height=800,
        showlegend=True
    )
    
    return fig

def create_sentiment_chart(sentiment_scores):
    """Create sentiment analysis visualization."""
    if not sentiment_scores:
        return None
    
    # Create sample sentiment data for demonstration
    dates = pd.date_range(start=datetime.now() - timedelta(days=30), end=datetime.now(), freq='D')
    np.random.seed(42)
    sentiment_data = pd.DataFrame({
        'Date': dates,
        'Sentiment': np.random.normal(0, 0.3, len(dates)),
        'Volume': np.random.randint(50, 200, len(dates))
    })
    
    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxis=True,
        subplot_titles=('Market Sentiment Over Time', 'Sentiment Volume'),
        vertical_spacing=0.1
    )
    
    # Sentiment line chart
    colors = ['red' if x < -0.1 else 'green' if x > 0.1 else 'gray' for x in sentiment_data['Sentiment']]
    
    fig.add_trace(
        go.Scatter(
            x=sentiment_data['Date'],
            y=sentiment_data['Sentiment'],
            mode='lines+markers',
            name='Sentiment Score',
            line=dict(color='blue'),
            marker=dict(color=colors, size=6)
        ),
        row=1, col=1
    )
    
    # Add sentiment zones
    fig.add_hline(y=0.1, line_dash="dash", line_color="green", row=1, col=1, annotation_text="Positive")
    fig.add_hline(y=-0.1, line_dash="dash", line_color="red", row=1, col=1, annotation_text="Negative")
    fig.add_hline(y=0, line_dash="solid", line_color="gray", row=1, col=1)
    
    # Sentiment volume
    fig.add_trace(
        go.Bar(
            x=sentiment_data['Date'],
            y=sentiment_data['Volume'],
            name='Sentiment Volume',
            marker_color='lightcoral'
        ),
        row=2, col=1
    )
    
    fig.update_layout(
        title='Market Sentiment Analysis',
        height=600,
        showlegend=True
    )
    
    return fig

def main():
    """Main dashboard function."""
    
    # Header
    st.markdown('<h1 class="main-header">📈 Stock Market Sentiment & Price Prediction</h1>', unsafe_allow_html=True)
    
    # Sidebar
    st.sidebar.header("Configuration")
    
    # Stock selection
    default_stocks = ['AAPL', 'GOOGL', 'MSFT', 'TSLA', 'AMZN', 'NVDA']
    selected_stock = st.sidebar.selectbox(
        "Select Stock Symbol",
        default_stocks + ['Custom'],
        index=0
    )
    
    if selected_stock == 'Custom':
        selected_stock = st.sidebar.text_input("Enter Stock Symbol", value="AAPL").upper()
    
    # Time period selection
    period_options = {
        '1 Month': '1mo',
        '3 Months': '3mo',
        '6 Months': '6mo',
        '1 Year': '1y',
        '2 Years': '2y'
    }
    selected_period = st.sidebar.selectbox(
        "Select Time Period",
        list(period_options.keys()),
        index=2
    )
    
    # Analysis options
    st.sidebar.header("Analysis Options")
    show_technical = st.sidebar.checkbox("Show Technical Indicators", value=True)
    show_sentiment = st.sidebar.checkbox("Show Sentiment Analysis", value=True)
    show_predictions = st.sidebar.checkbox("Show Price Predictions", value=True)
    
    # Auto-refresh option
    auto_refresh = st.sidebar.checkbox("Auto Refresh (5 min)", value=False)
    if auto_refresh:
        time.sleep(300)  # 5 minutes
        st.rerun()
    
    # Main content
    if st.sidebar.button("🔄 Refresh Data") or selected_stock not in st.session_state.stock_data:
        with st.spinner(f"Loading data for {selected_stock}..."):
            try:
                # Load stock data
                stock_data = load_stock_data(selected_stock, period_options[selected_period])
                
                if stock_data.empty:
                    st.error(f"No data found for {selected_stock}. Please check the symbol.")
                    return
                
                st.session_state.stock_data[selected_stock] = stock_data
                st.success(f"Data loaded successfully for {selected_stock}")
                
            except Exception as e:
                st.error(f"Error loading data: {str(e)}")
                return
    
    if selected_stock in st.session_state.stock_data:
        df = st.session_state.stock_data[selected_stock]
        
        # Key metrics
        col1, col2, col3, col4, col5 = st.columns(5)
        
        current_price = df['Close'].iloc[-1]
        prev_price = df['Close'].iloc[-2]
        price_change = current_price - prev_price
        price_change_pct = (price_change / prev_price) * 100
        
        with col1:
            st.metric(
                label="Current Price",
                value=f"${current_price:.2f}",
                delta=f"{price_change:+.2f} ({price_change_pct:+.2f}%)"
            )
        
        with col2:
            st.metric(
                label="Volume",
                value=f"{df['Volume'].iloc[-1]:,.0f}",
                delta=f"{df['Volume'].iloc[-1] - df['Volume'].iloc[-2]:+,.0f}"
            )
        
        with col3:
            high_52w = df['High'].max()
            low_52w = df['Low'].min()
            st.metric(
                label="52W High",
                value=f"${high_52w:.2f}"
            )
        
        with col4:
            st.metric(
                label="52W Low",
                value=f"${low_52w:.2f}"
            )
        
        with col5:
            if 'RSI' in df.columns:
                current_rsi = df['RSI'].iloc[-1]
                st.metric(
                    label="RSI",
                    value=f"{current_rsi:.1f}"
                )
        
        # Price chart
        st.subheader("📊 Price Analysis")
        price_fig = create_price_chart(df, selected_stock)
        st.plotly_chart(price_fig, use_container_width=True)
        
        # Sentiment analysis section
        if show_sentiment:
            st.subheader("💭 Sentiment Analysis")
            
            col1, col2 = st.columns([2, 1])
            
            with col1:
                # Create and display sentiment chart
                sentiment_fig = create_sentiment_chart({})
                if sentiment_fig:
                    st.plotly_chart(sentiment_fig, use_container_width=True)
            
            with col2:
                st.markdown("### Current Sentiment")
                
                # Sample sentiment metrics
                sentiment_score = np.random.normal(0.1, 0.2)
                if sentiment_score > 0.1:
                    sentiment_label = "Positive"
                    sentiment_class = "sentiment-positive"
                elif sentiment_score < -0.1:
                    sentiment_label = "Negative"
                    sentiment_class = "sentiment-negative"
                else:
                    sentiment_label = "Neutral"
                    sentiment_class = "sentiment-neutral"
                
                st.markdown(f'<div class="metric-card">', unsafe_allow_html=True)
                st.markdown(f'**Overall Sentiment:** <span class="{sentiment_class}">{sentiment_label}</span>', unsafe_allow_html=True)
                st.markdown(f'**Score:** {sentiment_score:.3f}', unsafe_allow_html=True)
                st.markdown(f'**Confidence:** {abs(sentiment_score) * 100:.1f}%', unsafe_allow_html=True)
                st.markdown('</div>', unsafe_allow_html=True)
                
                # Sentiment sources
                st.markdown("### Data Sources")
                st.markdown("- 📰 Financial News")
                st.markdown("- 🐦 Twitter/X")
                st.markdown("- 💬 Reddit")
                st.markdown("- 📊 Market Data")
        
        # Price predictions section
        if show_predictions:
            st.subheader("🔮 Price Predictions")
            
            col1, col2 = st.columns([2, 1])
            
            with col1:
                # Create prediction visualization
                future_dates = pd.date_range(
                    start=df.index[-1] + timedelta(days=1),
                    periods=5,
                    freq='D'
                )
                
                # Sample predictions
                np.random.seed(42)
                last_price = df['Close'].iloc[-1]
                predictions = last_price * (1 + np.cumsum(np.random.normal(0.001, 0.02, 5)))
                
                pred_fig = go.Figure()
                
                # Historical prices
                pred_fig.add_trace(
                    go.Scatter(
                        x=df.index[-30:],
                        y=df['Close'].iloc[-30:],
                        mode='lines',
                        name='Historical',
                        line=dict(color='blue')
                    )
                )
                
                # Predictions
                pred_fig.add_trace(
                    go.Scatter(
                        x=future_dates,
                        y=predictions,
                        mode='lines+markers',
                        name='Predictions',
                        line=dict(color='red', dash='dash')
                    )
                )
                
                pred_fig.update_layout(
                    title='Price Predictions (Next 5 Days)',
                    xaxis_title='Date',
                    yaxis_title='Price ($)',
                    height=400
                )
                
                st.plotly_chart(pred_fig, use_container_width=True)
            
            with col2:
                st.markdown("### Prediction Summary")
                
                for i, (date, pred) in enumerate(zip(future_dates, predictions)):
                    change = pred - last_price
                    change_pct = (change / last_price) * 100
                    
                    st.markdown(f'<div class="metric-card">', unsafe_allow_html=True)
                    st.markdown(f'**Day {i+1}** ({date.strftime("%m/%d")})')
                    st.markdown(f'Price: ${pred:.2f}')
                    st.markdown(f'Change: {change:+.2f} ({change_pct:+.2f}%)')
                    st.markdown('</div>', unsafe_allow_html=True)
                    st.markdown("")
        
        # Data table
        if st.expander("📋 Raw Data"):
            st.dataframe(df.tail(20), use_container_width=True)
    
    # Footer
    st.markdown("---")
    st.markdown(
        "💡 **Note:** This is a demonstration dashboard. In a production environment, "
        "sentiment data would be collected from real APIs and models would be trained on historical data."
    )

if __name__ == "__main__":
    main()
