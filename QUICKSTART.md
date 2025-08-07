# 🚀 Quick Start Guide

## Stock Market Sentiment Analysis & Price Prediction

### 📋 Prerequisites
- Python 3.8 or higher installed
- Internet connection for downloading packages and stock data

### 🔧 One-Time Setup (Install Dependencies)

**Windows:**
```bash
# Double-click or run in terminal
setup_env.bat
```

**Linux/Mac:**
```bash
# Make executable and run
chmod +x setup_env.sh
./setup_env.sh
```

This will:
- ✅ Create a virtual environment (`venv` folder)
- ✅ Install all required packages automatically
- ✅ Only needs to be done ONCE!

### 🎯 Running the Project

After the one-time setup, simply run:

```bash
python main.py
```

This will:
1. Check if you're in the virtual environment
2. Verify all packages are installed
3. Show you a menu with options:
   - 🚀 Launch Dashboard (Streamlit web interface)
   - 📊 Run Data Collection Demo
   - 💭 Run Sentiment Analysis Demo

### 🌐 Dashboard Features

The Streamlit dashboard includes:
- **Real-time stock price charts** with technical indicators
- **Interactive visualizations** with candlestick charts
- **Sentiment analysis display** (simulated data for demo)
- **Price prediction charts** (sample predictions)
- **Multiple stock selection** (AAPL, GOOGL, MSFT, TSLA, AMZN, NVDA)

### 📁 Project Structure

```
windsurf-project/
├── venv/                    # Virtual environment (created automatically)
├── src/
│   ├── data_collection/     # Stock data collection modules
│   ├── sentiment_analysis/  # NLP and sentiment analysis
│   └── price_prediction/    # ML models for price forecasting
├── dashboard/               # Streamlit web interface
├── config/                  # Configuration files
├── data/                    # Data storage (created automatically)
├── setup_env.bat           # Windows setup script
├── setup_env.sh            # Linux/Mac setup script
├── main.py                 # Main launcher
└── README.md               # Full project documentation
```

### 🔑 API Keys (Optional)

For real data collection, you can add API keys to `config/config.py`:
- Alpha Vantage API (stock data)
- Twitter API (sentiment data)
- Reddit API (sentiment data)

The project works without these keys using demo data.

### 🎨 Customization

- **Add new stocks**: Edit the stock list in `main.py`
- **Modify time periods**: Change the period parameter in data collection
- **Customize dashboard**: Edit `dashboard/streamlit_app.py`
- **Add new models**: Extend the modules in `src/`

### 🐛 Troubleshooting

**Issue: "Module not found"**
- Solution: Run `setup_env.bat` (Windows) or `./setup_env.sh` (Linux/Mac)

**Issue: "Virtual environment not activated"**
- Solution: The setup scripts handle this automatically

**Issue: "No data found for symbol"**
- Solution: Check internet connection and try again

### 📈 Resume Value

This project demonstrates:
- ✅ **Advanced NLP** (sentiment analysis with multiple models)
- ✅ **Time Series Forecasting** (LSTM, Random Forest, Prophet)
- ✅ **Full-Stack Development** (data pipeline + web interface)
- ✅ **Financial Domain Knowledge** (technical indicators, market analysis)
- ✅ **Modern ML Practices** (ensemble methods, model evaluation)
- ✅ **Professional Code Structure** (modular, documented, deployable)

---

**🎉 You're ready to impress employers with this comprehensive data science project!**
