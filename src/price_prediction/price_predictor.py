"""
Stock price prediction module using multiple time series and ML models.
Includes LSTM, ARIMA, and Prophet implementations.
"""

import pandas as pd
import numpy as np
from typing import List, Dict, Tuple, Optional
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# ML and time series libraries
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.ensemble import RandomForestRegressor
import joblib

# Deep learning
try:
    import torch
    import torch.nn as nn
    from torch.utils.data import Dataset, DataLoader
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

# Time series
try:
    from prophet import Prophet
    PROPHET_AVAILABLE = True
except ImportError:
    PROPHET_AVAILABLE = False

from loguru import logger
import sys
import os

class StockDataset(Dataset):
    """PyTorch Dataset for stock price sequences."""
    
    def __init__(self, sequences, targets):
        self.sequences = sequences
        self.targets = targets
    
    def __len__(self):
        return len(self.sequences)
    
    def __getitem__(self, idx):
        return torch.FloatTensor(self.sequences[idx]), torch.FloatTensor([self.targets[idx]])

class LSTMModel(nn.Module):
    """LSTM model for stock price prediction."""
    
    def __init__(self, input_size, hidden_size=50, num_layers=2, dropout=0.2):
        super(LSTMModel, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, 
                           batch_first=True, dropout=dropout)
        self.dropout = nn.Dropout(dropout)
        self.linear = nn.Linear(hidden_size, 1)
        
    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        # Take the last output
        lstm_out = lstm_out[:, -1, :]
        lstm_out = self.dropout(lstm_out)
        output = self.linear(lstm_out)
        return output

class PricePredictor:
    """Multi-model stock price prediction system."""
    
    def __init__(self, sequence_length: int = 60, prediction_days: int = 5):
        """
        Initialize price predictor.
        
        Args:
            sequence_length: Number of days to look back for prediction
            prediction_days: Number of days to predict ahead
        """
        self.sequence_length = sequence_length
        self.prediction_days = prediction_days
        self.scaler = MinMaxScaler()
        self.feature_scaler = StandardScaler()
        
        # Models
        self.lstm_model = None
        self.rf_model = None
        self.prophet_model = None
        
        # Model performance tracking
        self.model_performance = {}
        
    def prepare_data(self, df: pd.DataFrame, target_column: str = 'Close', 
                    feature_columns: List[str] = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Prepare data for training/prediction.
        
        Args:
            df: DataFrame with stock data
            target_column: Column to predict
            feature_columns: Additional feature columns
            
        Returns:
            Tuple of (sequences, targets, features)
        """
        if feature_columns is None:
            feature_columns = ['Open', 'High', 'Low', 'Volume', 'SMA_20', 'RSI', 'MACD']
        
        # Ensure we have the required columns
        available_features = [col for col in feature_columns if col in df.columns]
        if not available_features:
            available_features = ['Open', 'High', 'Low', 'Volume']
        
        # Scale the target variable
        target_data = df[target_column].values.reshape(-1, 1)
        scaled_target = self.scaler.fit_transform(target_data)
        
        # Scale features
        feature_data = df[available_features].fillna(method='ffill').fillna(method='bfill')
        scaled_features = self.feature_scaler.fit_transform(feature_data)
        
        # Create sequences
        sequences = []
        targets = []
        features = []
        
        for i in range(self.sequence_length, len(scaled_target) - self.prediction_days + 1):
            # Input sequence
            seq = scaled_target[i-self.sequence_length:i, 0]
            sequences.append(seq)
            
            # Target (next day's price)
            target = scaled_target[i + self.prediction_days - 1, 0]
            targets.append(target)
            
            # Additional features for the current time step
            feature_vec = scaled_features[i-1]  # Features from the last day in sequence
            features.append(feature_vec)
        
        return np.array(sequences), np.array(targets), np.array(features)
    
    def train_lstm_model(self, sequences: np.ndarray, targets: np.ndarray, 
                        epochs: int = 100, batch_size: int = 32) -> Dict[str, float]:
        """
        Train LSTM model.
        
        Args:
            sequences: Input sequences
            targets: Target values
            epochs: Training epochs
            batch_size: Batch size
            
        Returns:
            Training metrics
        """
        if not TORCH_AVAILABLE:
            logger.error("PyTorch not available. Cannot train LSTM model.")
            return {}
        
        # Split data
        split_idx = int(0.8 * len(sequences))
        train_seq, val_seq = sequences[:split_idx], sequences[split_idx:]
        train_targets, val_targets = targets[:split_idx], targets[split_idx:]
        
        # Create datasets
        train_dataset = StockDataset(train_seq, train_targets)
        val_dataset = StockDataset(val_seq, val_targets)
        
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size)
        
        # Initialize model
        input_size = 1  # Only using price sequence
        self.lstm_model = LSTMModel(input_size)
        criterion = nn.MSELoss()
        optimizer = torch.optim.Adam(self.lstm_model.parameters(), lr=0.001)
        
        # Training loop
        train_losses = []
        val_losses = []
        
        for epoch in range(epochs):
            # Training
            self.lstm_model.train()
            train_loss = 0
            for batch_seq, batch_targets in train_loader:
                batch_seq = batch_seq.unsqueeze(-1)  # Add feature dimension
                
                optimizer.zero_grad()
                outputs = self.lstm_model(batch_seq)
                loss = criterion(outputs.squeeze(), batch_targets.squeeze())
                loss.backward()
                optimizer.step()
                
                train_loss += loss.item()
            
            # Validation
            self.lstm_model.eval()
            val_loss = 0
            with torch.no_grad():
                for batch_seq, batch_targets in val_loader:
                    batch_seq = batch_seq.unsqueeze(-1)
                    outputs = self.lstm_model(batch_seq)
                    loss = criterion(outputs.squeeze(), batch_targets.squeeze())
                    val_loss += loss.item()
            
            train_losses.append(train_loss / len(train_loader))
            val_losses.append(val_loss / len(val_loader))
            
            if epoch % 20 == 0:
                logger.info(f"Epoch {epoch}: Train Loss: {train_losses[-1]:.6f}, Val Loss: {val_losses[-1]:.6f}")
        
        # Calculate final metrics
        metrics = {
            'final_train_loss': train_losses[-1],
            'final_val_loss': val_losses[-1],
            'min_val_loss': min(val_losses),
            'epochs_trained': epochs
        }
        
        self.model_performance['lstm'] = metrics
        logger.info(f"LSTM training completed. Final validation loss: {metrics['final_val_loss']:.6f}")
        
        return metrics
    
    def train_random_forest(self, sequences: np.ndarray, targets: np.ndarray, 
                           features: np.ndarray) -> Dict[str, float]:
        """
        Train Random Forest model.
        
        Args:
            sequences: Input sequences (flattened for RF)
            targets: Target values
            features: Additional features
            
        Returns:
            Training metrics
        """
        # Flatten sequences and combine with features
        flattened_sequences = sequences.reshape(sequences.shape[0], -1)
        X = np.concatenate([flattened_sequences, features], axis=1)
        
        # Split data
        split_idx = int(0.8 * len(X))
        X_train, X_val = X[:split_idx], X[split_idx:]
        y_train, y_val = targets[:split_idx], targets[split_idx:]
        
        # Train model
        self.rf_model = RandomForestRegressor(
            n_estimators=100,
            max_depth=10,
            random_state=42,
            n_jobs=-1
        )
        
        self.rf_model.fit(X_train, y_train)
        
        # Evaluate
        train_pred = self.rf_model.predict(X_train)
        val_pred = self.rf_model.predict(X_val)
        
        metrics = {
            'train_mse': mean_squared_error(y_train, train_pred),
            'val_mse': mean_squared_error(y_val, val_pred),
            'train_mae': mean_absolute_error(y_train, train_pred),
            'val_mae': mean_absolute_error(y_val, val_pred)
        }
        
        self.model_performance['random_forest'] = metrics
        logger.info(f"Random Forest training completed. Validation MSE: {metrics['val_mse']:.6f}")
        
        return metrics
    
    def train_prophet_model(self, df: pd.DataFrame, target_column: str = 'Close') -> Dict[str, float]:
        """
        Train Prophet model.
        
        Args:
            df: DataFrame with date index and target column
            target_column: Column to predict
            
        Returns:
            Training metrics
        """
        if not PROPHET_AVAILABLE:
            logger.error("Prophet not available. Cannot train Prophet model.")
            return {}
        
        # Prepare data for Prophet
        prophet_df = df.reset_index()
        prophet_df = prophet_df[['Date', target_column]].rename(columns={'Date': 'ds', target_column: 'y'})
        
        # Split data
        split_date = prophet_df['ds'].quantile(0.8)
        train_df = prophet_df[prophet_df['ds'] <= split_date]
        val_df = prophet_df[prophet_df['ds'] > split_date]
        
        # Train model
        self.prophet_model = Prophet(
            daily_seasonality=True,
            weekly_seasonality=True,
            yearly_seasonality=True,
            changepoint_prior_scale=0.05
        )
        
        self.prophet_model.fit(train_df)
        
        # Make predictions on validation set
        val_forecast = self.prophet_model.predict(val_df[['ds']])
        
        # Calculate metrics
        val_mse = mean_squared_error(val_df['y'], val_forecast['yhat'])
        val_mae = mean_absolute_error(val_df['y'], val_forecast['yhat'])
        
        metrics = {
            'val_mse': val_mse,
            'val_mae': val_mae
        }
        
        self.model_performance['prophet'] = metrics
        logger.info(f"Prophet training completed. Validation MSE: {metrics['val_mse']:.6f}")
        
        return metrics
    
    def predict_lstm(self, last_sequence: np.ndarray) -> float:
        """Make prediction using LSTM model."""
        if self.lstm_model is None or not TORCH_AVAILABLE:
            return 0.0
        
        self.lstm_model.eval()
        with torch.no_grad():
            sequence_tensor = torch.FloatTensor(last_sequence).unsqueeze(0).unsqueeze(-1)
            prediction = self.lstm_model(sequence_tensor)
            return prediction.item()
    
    def predict_random_forest(self, last_sequence: np.ndarray, features: np.ndarray) -> float:
        """Make prediction using Random Forest model."""
        if self.rf_model is None:
            return 0.0
        
        # Flatten sequence and combine with features
        flattened_sequence = last_sequence.reshape(1, -1)
        X = np.concatenate([flattened_sequence, features.reshape(1, -1)], axis=1)
        
        prediction = self.rf_model.predict(X)
        return prediction[0]
    
    def predict_prophet(self, periods: int = 1) -> pd.DataFrame:
        """Make prediction using Prophet model."""
        if self.prophet_model is None:
            return pd.DataFrame()
        
        future = self.prophet_model.make_future_dataframe(periods=periods)
        forecast = self.prophet_model.predict(future)
        
        return forecast[['ds', 'yhat', 'yhat_lower', 'yhat_upper']].tail(periods)
    
    def ensemble_predict(self, last_sequence: np.ndarray, features: np.ndarray) -> Dict[str, float]:
        """
        Make ensemble prediction using all available models.
        
        Args:
            last_sequence: Last sequence of prices (scaled)
            features: Additional features (scaled)
            
        Returns:
            Dictionary with individual and ensemble predictions
        """
        predictions = {}
        
        # LSTM prediction
        if self.lstm_model is not None:
            lstm_pred = self.predict_lstm(last_sequence)
            predictions['lstm'] = lstm_pred
        
        # Random Forest prediction
        if self.rf_model is not None:
            rf_pred = self.predict_random_forest(last_sequence, features)
            predictions['random_forest'] = rf_pred
        
        # Prophet prediction (requires different input format)
        if self.prophet_model is not None:
            prophet_forecast = self.predict_prophet(self.prediction_days)
            if not prophet_forecast.empty:
                predictions['prophet'] = prophet_forecast['yhat'].iloc[-1]
        
        # Ensemble prediction (weighted average based on validation performance)
        if predictions:
            weights = self._calculate_model_weights()
            ensemble_pred = sum(pred * weights.get(model, 1.0) for model, pred in predictions.items())
            ensemble_pred /= sum(weights.get(model, 1.0) for model in predictions.keys())
            predictions['ensemble'] = ensemble_pred
        
        return predictions
    
    def _calculate_model_weights(self) -> Dict[str, float]:
        """Calculate model weights based on validation performance."""
        weights = {}
        
        for model_name, metrics in self.model_performance.items():
            if 'val_mse' in metrics:
                # Lower MSE = higher weight
                weights[model_name] = 1.0 / (1.0 + metrics['val_mse'])
            elif 'final_val_loss' in metrics:
                weights[model_name] = 1.0 / (1.0 + metrics['final_val_loss'])
            else:
                weights[model_name] = 1.0
        
        return weights
    
    def save_models(self, filepath: str):
        """Save trained models to disk."""
        models_data = {
            'scaler': self.scaler,
            'feature_scaler': self.feature_scaler,
            'sequence_length': self.sequence_length,
            'prediction_days': self.prediction_days,
            'model_performance': self.model_performance
        }
        
        # Save sklearn models
        if self.rf_model is not None:
            models_data['rf_model'] = self.rf_model
        
        # Save Prophet model
        if self.prophet_model is not None:
            models_data['prophet_model'] = self.prophet_model
        
        # Save PyTorch model state dict
        if self.lstm_model is not None:
            models_data['lstm_state_dict'] = self.lstm_model.state_dict()
            models_data['lstm_architecture'] = {
                'input_size': 1,
                'hidden_size': self.lstm_model.hidden_size,
                'num_layers': self.lstm_model.num_layers
            }
        
        joblib.dump(models_data, filepath)
        logger.info(f"Models saved to {filepath}")
    
    def load_models(self, filepath: str):
        """Load trained models from disk."""
        models_data = joblib.load(filepath)
        
        self.scaler = models_data['scaler']
        self.feature_scaler = models_data['feature_scaler']
        self.sequence_length = models_data['sequence_length']
        self.prediction_days = models_data['prediction_days']
        self.model_performance = models_data['model_performance']
        
        # Load sklearn models
        if 'rf_model' in models_data:
            self.rf_model = models_data['rf_model']
        
        # Load Prophet model
        if 'prophet_model' in models_data:
            self.prophet_model = models_data['prophet_model']
        
        # Load PyTorch model
        if 'lstm_state_dict' in models_data and TORCH_AVAILABLE:
            arch = models_data['lstm_architecture']
            self.lstm_model = LSTMModel(
                arch['input_size'], 
                arch['hidden_size'], 
                arch['num_layers']
            )
            self.lstm_model.load_state_dict(models_data['lstm_state_dict'])
            self.lstm_model.eval()
        
        logger.info(f"Models loaded from {filepath}")

def main():
    """Test the price predictor."""
    # This would typically use real stock data
    # For testing, we'll create some dummy data
    dates = pd.date_range(start='2023-01-01', end='2024-01-01', freq='D')
    np.random.seed(42)
    prices = 100 + np.cumsum(np.random.randn(len(dates)) * 0.5)
    
    df = pd.DataFrame({
        'Date': dates,
        'Close': prices,
        'Open': prices * (1 + np.random.randn(len(dates)) * 0.01),
        'High': prices * (1 + np.abs(np.random.randn(len(dates))) * 0.02),
        'Low': prices * (1 - np.abs(np.random.randn(len(dates))) * 0.02),
        'Volume': np.random.randint(1000000, 10000000, len(dates))
    })
    df.set_index('Date', inplace=True)
    
    print("Testing Price Predictor...")
    predictor = PricePredictor(sequence_length=30, prediction_days=1)
    
    # Prepare data
    sequences, targets, features = predictor.prepare_data(df)
    print(f"Data prepared: {sequences.shape}, {targets.shape}, {features.shape}")
    
    # Train Random Forest (fastest for testing)
    rf_metrics = predictor.train_random_forest(sequences, targets, features)
    print(f"Random Forest metrics: {rf_metrics}")

if __name__ == "__main__":
    main()
