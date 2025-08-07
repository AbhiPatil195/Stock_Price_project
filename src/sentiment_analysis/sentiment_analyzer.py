"""
Sentiment analysis module for financial text data.
Supports multiple models including VADER, TextBlob, and FinBERT.
"""

import pandas as pd
import numpy as np
from typing import List, Dict, Tuple, Optional
import re
from datetime import datetime
from loguru import logger
import sys
import os

# NLP libraries
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from textblob import TextBlob
import nltk
from transformers import pipeline, AutoTokenizer, AutoModelForSequenceClassification

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

class SentimentAnalyzer:
    """Multi-model sentiment analysis for financial text."""
    
    def __init__(self, use_finbert: bool = True):
        """
        Initialize sentiment analyzer.
        
        Args:
            use_finbert: Whether to load FinBERT model (requires internet connection)
        """
        self.vader_analyzer = SentimentIntensityAnalyzer()
        self.use_finbert = use_finbert
        self.finbert_pipeline = None
        
        if use_finbert:
            try:
                # Load pre-trained FinBERT model for financial sentiment
                model_name = "ProsusAI/finbert"
                self.finbert_pipeline = pipeline(
                    "sentiment-analysis",
                    model=model_name,
                    tokenizer=model_name,
                    return_all_scores=True
                )
                logger.info("FinBERT model loaded successfully")
            except Exception as e:
                logger.warning(f"Could not load FinBERT model: {str(e)}")
                self.use_finbert = False
    
    def clean_text(self, text: str) -> str:
        """Clean and preprocess text for sentiment analysis."""
        if not isinstance(text, str):
            return ""
        
        # Remove URLs
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        
        # Remove user mentions and hashtags (keep the text)
        text = re.sub(r'@\w+|#\w+', '', text)
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        # Remove special characters but keep punctuation for sentiment
        text = re.sub(r'[^\w\s.,!?-]', '', text)
        
        return text
    
    def analyze_vader_sentiment(self, text: str) -> Dict[str, float]:
        """
        Analyze sentiment using VADER.
        
        Args:
            text: Input text
            
        Returns:
            Dictionary with sentiment scores
        """
        cleaned_text = self.clean_text(text)
        scores = self.vader_analyzer.polarity_scores(cleaned_text)
        
        return {
            'vader_positive': scores['pos'],
            'vader_neutral': scores['neu'],
            'vader_negative': scores['neg'],
            'vader_compound': scores['compound']
        }
    
    def analyze_textblob_sentiment(self, text: str) -> Dict[str, float]:
        """
        Analyze sentiment using TextBlob.
        
        Args:
            text: Input text
            
        Returns:
            Dictionary with sentiment scores
        """
        cleaned_text = self.clean_text(text)
        blob = TextBlob(cleaned_text)
        
        return {
            'textblob_polarity': blob.sentiment.polarity,
            'textblob_subjectivity': blob.sentiment.subjectivity
        }
    
    def analyze_finbert_sentiment(self, text: str) -> Dict[str, float]:
        """
        Analyze sentiment using FinBERT.
        
        Args:
            text: Input text
            
        Returns:
            Dictionary with sentiment scores
        """
        if not self.use_finbert or self.finbert_pipeline is None:
            return {
                'finbert_positive': 0.0,
                'finbert_negative': 0.0,
                'finbert_neutral': 0.0
            }
        
        try:
            cleaned_text = self.clean_text(text)
            if len(cleaned_text.strip()) == 0:
                return {
                    'finbert_positive': 0.0,
                    'finbert_negative': 0.0,
                    'finbert_neutral': 0.0
                }
            
            # Truncate text if too long (FinBERT has token limits)
            if len(cleaned_text) > 512:
                cleaned_text = cleaned_text[:512]
            
            results = self.finbert_pipeline(cleaned_text)[0]
            
            # Convert to dictionary format
            sentiment_scores = {
                'finbert_positive': 0.0,
                'finbert_negative': 0.0,
                'finbert_neutral': 0.0
            }
            
            for result in results:
                label = result['label'].lower()
                score = result['score']
                sentiment_scores[f'finbert_{label}'] = score
            
            return sentiment_scores
            
        except Exception as e:
            logger.error(f"Error in FinBERT sentiment analysis: {str(e)}")
            return {
                'finbert_positive': 0.0,
                'finbert_negative': 0.0,
                'finbert_neutral': 0.0
            }
    
    def analyze_comprehensive_sentiment(self, text: str) -> Dict[str, float]:
        """
        Perform comprehensive sentiment analysis using all available models.
        
        Args:
            text: Input text
            
        Returns:
            Dictionary with all sentiment scores and composite metrics
        """
        results = {}
        
        # VADER sentiment
        vader_results = self.analyze_vader_sentiment(text)
        results.update(vader_results)
        
        # TextBlob sentiment
        textblob_results = self.analyze_textblob_sentiment(text)
        results.update(textblob_results)
        
        # FinBERT sentiment
        finbert_results = self.analyze_finbert_sentiment(text)
        results.update(finbert_results)
        
        # Calculate composite sentiment scores
        results.update(self._calculate_composite_sentiment(results))
        
        return results
    
    def _calculate_composite_sentiment(self, scores: Dict[str, float]) -> Dict[str, float]:
        """Calculate composite sentiment metrics from individual model scores."""
        composite = {}
        
        # Weighted average of positive sentiments
        positive_scores = []
        if 'vader_compound' in scores and scores['vader_compound'] > 0:
            positive_scores.append(scores['vader_compound'])
        if 'textblob_polarity' in scores and scores['textblob_polarity'] > 0:
            positive_scores.append(scores['textblob_polarity'])
        if 'finbert_positive' in scores:
            positive_scores.append(scores['finbert_positive'])
        
        composite['composite_positive'] = np.mean(positive_scores) if positive_scores else 0.0
        
        # Weighted average of negative sentiments
        negative_scores = []
        if 'vader_compound' in scores and scores['vader_compound'] < 0:
            negative_scores.append(abs(scores['vader_compound']))
        if 'textblob_polarity' in scores and scores['textblob_polarity'] < 0:
            negative_scores.append(abs(scores['textblob_polarity']))
        if 'finbert_negative' in scores:
            negative_scores.append(scores['finbert_negative'])
        
        composite['composite_negative'] = np.mean(negative_scores) if negative_scores else 0.0
        
        # Overall sentiment score (-1 to 1)
        composite['composite_sentiment'] = composite['composite_positive'] - composite['composite_negative']
        
        # Sentiment classification
        if composite['composite_sentiment'] > 0.1:
            composite['sentiment_label'] = 'positive'
        elif composite['composite_sentiment'] < -0.1:
            composite['sentiment_label'] = 'negative'
        else:
            composite['sentiment_label'] = 'neutral'
        
        return composite
    
    def analyze_batch_sentiment(self, texts: List[str]) -> pd.DataFrame:
        """
        Analyze sentiment for a batch of texts.
        
        Args:
            texts: List of text strings
            
        Returns:
            DataFrame with sentiment analysis results
        """
        results = []
        
        for i, text in enumerate(texts):
            try:
                sentiment_scores = self.analyze_comprehensive_sentiment(text)
                sentiment_scores['text_id'] = i
                sentiment_scores['text'] = text[:100] + "..." if len(text) > 100 else text
                sentiment_scores['text_length'] = len(text)
                sentiment_scores['timestamp'] = datetime.now()
                
                results.append(sentiment_scores)
                
            except Exception as e:
                logger.error(f"Error analyzing text {i}: {str(e)}")
                continue
        
        return pd.DataFrame(results)
    
    def get_sentiment_summary(self, df: pd.DataFrame) -> Dict[str, float]:
        """
        Get summary statistics for sentiment analysis results.
        
        Args:
            df: DataFrame with sentiment analysis results
            
        Returns:
            Dictionary with summary statistics
        """
        if df.empty:
            return {}
        
        summary = {
            'total_texts': len(df),
            'avg_composite_sentiment': df['composite_sentiment'].mean(),
            'sentiment_std': df['composite_sentiment'].std(),
            'positive_ratio': (df['sentiment_label'] == 'positive').mean(),
            'negative_ratio': (df['sentiment_label'] == 'negative').mean(),
            'neutral_ratio': (df['sentiment_label'] == 'neutral').mean(),
            'avg_text_length': df['text_length'].mean()
        }
        
        return summary

def main():
    """Test the sentiment analyzer."""
    analyzer = SentimentAnalyzer(use_finbert=False)  # Set to True if you have internet connection
    
    # Test texts
    test_texts = [
        "Apple stock is performing exceptionally well this quarter!",
        "I'm worried about the market crash. Tesla might go down.",
        "The company reported steady earnings with no major changes.",
        "BREAKING: Major tech stocks surge after positive earnings reports!",
        "Market volatility continues as investors remain uncertain about future prospects."
    ]
    
    print("Testing sentiment analysis...")
    for i, text in enumerate(test_texts):
        print(f"\nText {i+1}: {text}")
        sentiment = analyzer.analyze_comprehensive_sentiment(text)
        print(f"Composite sentiment: {sentiment['composite_sentiment']:.3f}")
        print(f"Label: {sentiment['sentiment_label']}")
    
    # Test batch analysis
    print("\nTesting batch analysis...")
    batch_results = analyzer.analyze_batch_sentiment(test_texts)
    print(f"Batch results shape: {batch_results.shape}")
    
    summary = analyzer.get_sentiment_summary(batch_results)
    print(f"Summary: {summary}")

if __name__ == "__main__":
    main()
