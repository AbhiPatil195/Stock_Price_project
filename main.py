"""Main launcher script for Stock Market Sentiment Analysis & Price Prediction project."""

import os
import sys
import subprocess
from pathlib import Path

def check_virtual_environment():
    """Check if we're running in a virtual environment."""
    return hasattr(sys, 'real_prefix') or (hasattr(sys, 'base_prefix') and sys.base_prefix != sys.prefix)

def check_requirements():
    """Check if required packages are installed."""
    required_packages = {
        'streamlit': 'streamlit',
        'pandas': 'pandas', 
        'numpy': 'numpy',
        'plotly': 'plotly',
        'yfinance': 'yfinance',
        'nltk': 'nltk',
        'vaderSentiment': 'vaderSentiment',
        'textblob': 'textblob'
    }
    
    missing_packages = []
    for package_name, import_name in required_packages.items():
        try:
            __import__(import_name)
        except ImportError:
            missing_packages.append(package_name)
    
    if missing_packages:
        print(f"\n⚠️  Missing packages: {', '.join(missing_packages)}")
        print("\n📦 To install dependencies:")
        if os.name == 'nt':  # Windows
            print("   Run: setup_env.bat")
        else:  # Linux/Mac
            print("   Run: ./setup_env.sh")
        print("\n   This will create a virtual environment and install all dependencies.")
        return False
    
    return True

def setup_project():
    """Set up the project environment."""
    project_root = Path(__file__).parent
    
    # Create necessary directories
    directories = [
        'data/raw',
        'data/processed', 
        'data/models',
        'logs',
        'notebooks',
        'tests'
    ]
    
    for directory in directories:
        (project_root / directory).mkdir(parents=True, exist_ok=True)
    
    # Create config.py if it doesn't exist
    config_template = project_root / 'config' / 'config_template.py'
    config_file = project_root / 'config' / 'config.py'
    
    if not config_file.exists() and config_template.exists():
        import shutil
        shutil.copy(config_template, config_file)
        print("✅ Created config.py from template. Please update with your API keys.")
    
    print("✅ Project setup completed!")

def run_dashboard():
    """Launch the Streamlit dashboard."""
    dashboard_path = Path(__file__).parent / 'dashboard' / 'streamlit_app.py'
    
    if not dashboard_path.exists():
        print(f"❌ Dashboard not found at {dashboard_path}")
        return
    
    print("🚀 Launching Streamlit dashboard...")
    print("   Dashboard will open in your browser automatically.")
    print("   Press Ctrl+C to stop the server.")
    subprocess.run([sys.executable, '-m', 'streamlit', 'run', str(dashboard_path)])

def run_data_collection():
    """Run data collection script."""
    try:
        from src.data_collection.stock_data_collector import StockDataCollector
        
        print("📊 Running data collection...")
        collector = StockDataCollector()
        
        # Collect data for default stocks
        stocks = ['AAPL', 'GOOGL', 'MSFT', 'TSLA', 'AMZN']
        print(f"   Collecting data for: {', '.join(stocks)}")
        
        stock_data = collector.collect_multiple_stocks(stocks, period='3mo')
        
        print(f"✅ Successfully collected data for {len(stock_data)} stocks")
        
        # Display sample data
        for symbol, data in list(stock_data.items())[:2]:
            print(f"\n📈 {symbol} - Latest price: ${data['Close'].iloc[-1]:.2f}")
            print(f"   Data points: {len(data)} days")
        
        return stock_data
        
    except Exception as e:
        print(f"❌ Error in data collection: {str(e)}")
        return {}

def run_sentiment_analysis():
    """Run sentiment analysis demo."""
    try:
        from src.sentiment_analysis.sentiment_analyzer import SentimentAnalyzer
        
        print("💭 Running sentiment analysis demo...")
        analyzer = SentimentAnalyzer(use_finbert=False)
        
        sample_texts = [
            "Apple stock surges after strong quarterly earnings report!",
            "Market volatility continues as investors worry about economic outlook",
            "Tesla announces new factory, stock price remains stable", 
            "Tech stocks rally on positive AI developments",
            "Concerns about inflation impact on growth stocks"
        ]
        
        print(f"   Analyzing {len(sample_texts)} sample texts...")
        results = analyzer.analyze_batch_sentiment(sample_texts)
        
        print(f"✅ Analysis completed for {len(results)} texts\n")
        print("📊 Sample Results:")
        print("-" * 50)
        
        for _, row in results.head(3).iterrows():
            sentiment_emoji = "📈" if row['sentiment_label'] == 'positive' else "📉" if row['sentiment_label'] == 'negative' else "➡️"
            print(f"{sentiment_emoji} Text: {row['text']}")
            print(f"   Sentiment: {row['sentiment_label'].upper()} (Score: {row['composite_sentiment']:.3f})")
            print()
            
    except Exception as e:
        print(f"❌ Error in sentiment analysis: {str(e)}")

def main():
    """Main function with menu options."""
    print("=" * 70)
    print("📈 Stock Market Sentiment Analysis & Price Prediction")
    print("=" * 70)
    
    # Check virtual environment
    if check_virtual_environment():
        print("✅ Running in virtual environment")
    else:
        print("⚠️  Not running in virtual environment")
        print("   Recommended: Use setup_env.bat (Windows) or ./setup_env.sh (Linux/Mac)")
    
    if not check_requirements():
        input("\nPress Enter to exit...")
        return
    
    setup_project()
    
    while True:
        print("\n" + "=" * 50)
        print("Select an option:")
        print("1. 🚀 Launch Dashboard")
        print("2. 📊 Run Data Collection Demo")
        print("3. 💭 Run Sentiment Analysis Demo")
        print("4. 🚪 Exit")
        print("=" * 50)
        
        choice = input("\nEnter your choice (1-4): ").strip()
        
        if choice == '1':
            run_dashboard()
        elif choice == '2':
            run_data_collection()
        elif choice == '3':
            run_sentiment_analysis()
        elif choice == '4':
            print("👋 Goodbye!")
            break
        else:
            print("❌ Invalid choice. Please try again.")

if __name__ == "__main__":
    main()
