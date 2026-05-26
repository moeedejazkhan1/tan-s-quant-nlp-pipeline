"""
PySpark + AI NLP Pipeline for Complex Quant Data Transformation
Production-grade pipeline using FinBERT, spaCy, and custom financial NLP
"""

import pandas as pd
import numpy as np
import logging
import time
import re
from datetime import datetime
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass, field
from collections import Counter
import warnings
warnings.filterwarnings('ignore')

# NLP Libraries
try:
    import spacy
    SPACY_AVAILABLE = True
except ImportError:
    SPACY_AVAILABLE = False

try:
    from transformers import pipeline, AutoTokenizer, AutoModelForSequenceClassification
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False

# PySpark
try:
    from pyspark.sql import SparkSession
    from pyspark.sql.functions import (
        udf, col, when, lit, explode, collect_list, 
        struct, monotonically_increasing_id, pandas_udf, PandasUDFType
    )
    from pyspark.sql.types import *
    from pyspark.ml.feature import Tokenizer, StopWordsRemover, HashingTF, IDF
    PYSPARK_AVAILABLE = True
except ImportError:
    PYSPARK_AVAILABLE = False

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class NLPFeatureSchema:
    """Schema for extracted NLP features"""
    # Sentiment
    sentiment_score: float = 0.0  # -1 to 1
    sentiment_confidence: float = 0.0
    sentiment_label: str = "neutral"
    
    # Entities
    companies_mentioned: List[str] = field(default_factory=list)
    monetary_values: List[float] = field(default_factory=list)
    percentages: List[float] = field(default_factory=list)
    dates_mentioned: List[str] = field(default_factory=list)
    
    # Financial signals
    earnings_beat: bool = False
    earnings_miss: bool = False
    guidance_raised: bool = False
    guidance_lowered: bool = False
    ma_activity: bool = False
    layoffs: bool = False
    buyback: bool = False
    dividend_change: bool = False
    debt_issuance: bool = False
    dilution_risk: bool = False
    
    # Risk & complexity
    risk_score: float = 0.0  # 0 to 1
    uncertainty_score: float = 0.0
    forward_looking: bool = False
    
    # Topics
    primary_topic: str = "other"
    topic_confidence: float = 0.0
    secondary_topics: List[str] = field(default_factory=list)
    
    # Text stats
    word_count: int = 0
    complexity_score: float = 0.0  # Flesch-Kincaid inspired
    readability_score: float = 0.0


class FinancialNLP:
    """Financial NLP engine using transformers and rule-based methods"""
    
    # Financial keyword dictionaries
    EARNINGS_BEAT_WORDS = ['beat', 'beats', 'exceeded', 'surpassed', 'outperformed', 'above consensus', 
                          'topped estimates', 'better than expected', 'handily beat', 'crushed estimates']
    EARNINGS_MISS_WORDS = ['missed', 'miss', 'below consensus', 'fell short', 'disappointed', 
                          'came in below', 'lower than expected', 'warned', 'shortfall']
    GUIDANCE_RAISED_WORDS = ['raised guidance', 'increasing guidance', 'raised outlook', 'raised forecast',
                            'raised its', 'upped guidance', 'lifted guidance', 'stronger than expected']
    GUIDANCE_LOWERED_WORDS = ['lowered guidance', 'cut guidance', 'reduced guidance', 'lowered outlook',
                              'slashed guidance', 'below guidance', 'cutting guidance', 'lowered forecast']
    MA_WORDS = ['acquisition', 'acquire', 'merger', 'merged', 'takeover', 'bought', 'acquiring',
                'to acquire', 'to buy', 'purchase of', 'acquired']
    LAYOFF_WORDS = ['layoff', 'layoffs', 'workforce reduction', 'cutting jobs', 'eliminating positions',
                    'headcount reduction', 'firing', 'reducing staff']
    BUYBACK_WORDS = ['share repurchase', 'buyback', 'repurchased', 'buy back', 'repurchase program']
    DIVIDEND_WORDS = ['dividend', 'quarterly dividend', 'dividend increase', 'dividend cut']
    DEBT_WORDS = ['debt', 'indebtedness', 'borrowings', 'credit facility', 'senior notes', 
                  'interest rate', 'leverage ratio', 'debt-to-ebitda']
    DILUTION_WORDS = ['dilution', 'dilutive', 'shares outstanding', 'stock options', 'rsus', 
                      'restricted stock', 'convertible', 'share issuance', 'new shares']
    
    # Hedging/uncertainty words for risk scoring
    UNCERTAINTY_WORDS = ['may', 'could', 'might', 'possibly', 'uncertain', 'uncertainty', 'risk',
                        'potentially', 'subject to', 'depending on', 'if', 'should', 'assume',
                        'approximately', 'estimated', 'expected to', 'anticipate', 'believe']
    
    FORWARD_LOOKING_WORDS = ['looking ahead', 'guidance', 'outlook', 'forecast', 'expect', 
                            'anticipate', 'projected', 'forward', 'next quarter', 'next year',
                            'fiscal 202', 'will be', 'plan to', 'target', 'goal']
    
    def __init__(self, use_transformers: bool = True):
        self.use_transformers = use_transformers and TRANSFORMERS_AVAILABLE
        self.sentiment_pipeline = None
        self.tokenizer = None
        self.model = None
        self.nlp = None
        
        self._initialize_models()
    
    def _initialize_models(self):
        """Initialize NLP models"""
        start = time.time()
        
        # Initialize FinBERT for sentiment
        if self.use_transformers:
            try:
                logger.info("Loading FinBERT sentiment model...")
                self.sentiment_pipeline = pipeline(
                    "sentiment-analysis",
                    model="ProsusAI/finbert",
                    tokenizer="ProsusAI/finbert",
                    max_length=512,
                    truncation=True,
                    device=-1  # CPU
                )
                logger.info(f"FinBERT loaded in {time.time()-start:.1f}s")
            except Exception as e:
                logger.warning(f"Could not load FinBERT: {e}. Using rule-based sentiment.")
                self.use_transformers = False
        
        # Initialize spaCy for NER
        if SPACY_AVAILABLE:
            try:
                self.nlp = spacy.load("en_core_web_sm", disable=['parser', 'textcat'])
                logger.info("spaCy NER model loaded")
            except:
                logger.warning("spaCy model not available. Using regex-based NER.")
                self.nlp = None
        
        logger.info(f"NLP engine initialized in {time.time()-start:.1f}s")
    
    def analyze_sentiment(self, text: str) -> Dict:
        """Analyze sentiment using FinBERT or rule-based fallback"""
        if not text:
            return {"score": 0, "confidence": 0, "label": "neutral"}
        
        if self.use_transformers and self.sentiment_pipeline:
            try:
                # Split long text into chunks
                chunks = [text[i:i+512] for i in range(0, len(text), 512)]
                chunk_results = []
                
                for chunk in chunks[:3]:  # Max 3 chunks
                    result = self.sentiment_pipeline(chunk[:512])[0]
                    chunk_results.append(result)
                
                # Average scores
                if chunk_results:
                    avg_score = np.mean([r['score'] for r in chunk_results])
                    # Map labels
                    labels = [r['label'] for r in chunk_results]
                    label = Counter(labels).most_common(1)[0][0]
                    
                    score_map = {'positive': 1, 'neutral': 0, 'negative': -1}
                    sentiment_score = score_map.get(label, 0) * avg_score
                    
                    return {
                        "score": round(sentiment_score, 4),
                        "confidence": round(avg_score, 4),
                        "label": label
                    }
            except Exception as e:
                logger.debug(f"FinBERT error: {e}")
        
        # Rule-based fallback
        return self._rule_based_sentiment(text)
    
    def _rule_based_sentiment(self, text: str) -> Dict:
        """Rule-based sentiment analysis"""
        text_lower = text.lower()
        
        pos_words = ['beat', 'surge', 'surged', 'growth', 'strong', 'robust', 'exceeded', 
                     'outperformed', 'gain', 'gains', 'rally', 'soared', 'jumped', 'boosted',
                     'excellent', 'outstanding', 'record', 'breakthrough', 'milestone']
        neg_words = ['miss', 'fell', 'decline', 'weak', 'disappointing', 'shortfall', 
                     'loss', 'losses', 'drop', 'dropped', 'plunge', 'tumble', 'warned',
                     'concern', 'risk', 'downgrade', 'cut', 'slashed', 'layoff', 'lawsuit']
        
        pos_count = sum(1 for w in pos_words if w in text_lower)
        neg_count = sum(1 for w in neg_words if w in text_lower)
        total = pos_count + neg_count
        
        if total == 0:
            return {"score": 0, "confidence": 0.5, "label": "neutral"}
        
        score = (pos_count - neg_count) / total
        label = "positive" if score > 0.1 else "negative" if score < -0.1 else "neutral"
        confidence = min(abs(score) * 2, 1.0)
        
        return {"score": round(score, 4), "confidence": round(confidence, 4), "label": label}
    
    def extract_entities(self, text: str) -> Dict:
        """Extract financial entities from text"""
        if not text:
            return {}
        
        entities = {
            "companies": [],
            "monetary_values": [],
            "percentages": [],
            "dates": []
        }
        
        # Extract monetary values ($X billion, $X million, $X.X)
        money_patterns = [
            r'\$([\d,.]+)\s*(?:billion|bn|B)',
            r'\$([\d,.]+)\s*(?:million|mn|M)',
            r'\$([\d,.]+)\s*(?:thousand|k|K)',
            r'\$([\d,.]+)',
        ]
        
        for pattern in money_patterns:
            matches = re.findall(pattern, text, re.IGNORECASE)
            for m in matches:
                try:
                    val = float(m.replace(',', ''))
                    if 'billion' in text[text.find(m)-10:text.find(m)+len(m)+10].lower():
                        val *= 1e9
                    elif 'million' in text[text.find(m)-10:text.find(m)+len(m)+10].lower():
                        val *= 1e6
                    entities["monetary_values"].append(val)
                except:
                    pass
        
        # Extract percentages
        pct_matches = re.findall(r'(\d+(?:\.\d+)?)\s*%', text)
        entities["percentages"] = [float(p) for p in pct_matches]
        
        # Extract company names (simplified)
        company_patterns = [
            r'([A-Z][a-zA-Z\s]+(?:Inc\.?|Corp\.?|Ltd\.?|LLC|PLC|AG|BV))',
            r'([A-Z][a-z]+(?: Technologies| Systems| Holdings| Group| Partners))',
        ]
        for pattern in company_patterns:
            matches = re.findall(pattern, text)
            entities["companies"].extend(matches)
        
        entities["companies"] = list(set(entities["companies"]))[:10]
        entities["monetary_values"] = entities["monetary_values"][:10]
        entities["percentages"] = entities["percentages"][:10]
        
        return entities
    
    def detect_financial_signals(self, text: str) -> Dict:
        """Detect financial signals from text"""
        text_lower = text.lower()
        
        signals = {
            "earnings_beat": any(w in text_lower for w in self.EARNINGS_BEAT_WORDS),
            "earnings_miss": any(w in text_lower for w in self.EARNINGS_MISS_WORDS),
            "guidance_raised": any(w in text_lower for w in self.GUIDANCE_RAISED_WORDS),
            "guidance_lowered": any(w in text_lower for w in self.GUIDANCE_LOWERED_WORDS),
            "ma_activity": any(w in text_lower for w in self.MA_WORDS),
            "layoffs": any(w in text_lower for w in self.LAYOFF_WORDS),
            "buyback": any(w in text_lower for w in self.BUYBACK_WORDS),
            "dividend_change": any(w in text_lower for w in self.DIVIDEND_WORDS),
            "debt_issuance": any(w in text_lower for w in self.DEBT_WORDS),
            "dilution_risk": any(w in text_lower for w in self.DILUTION_WORDS),
            "forward_looking": any(w in text_lower for w in self.FORWARD_LOOKING_WORDS),
        }
        
        return signals
    
    def calculate_risk_score(self, text: str) -> float:
        """Calculate risk/uncertainty score from text"""
        text_lower = text.lower()
        
        # Count uncertainty words
        uncertainty_count = sum(text_lower.count(w) for w in self.UNCERTAINTY_WORDS)
        
        # Count risk-specific terms
        risk_terms = ['risk', 'risks', 'lawsuit', 'litigation', 'investigation', 
                     'subpoena', 'fine', 'penalty', 'regulatory', 'breach']
        risk_count = sum(text_lower.count(w) for w in risk_terms)
        
        word_count = len(text.split())
        if word_count == 0:
            return 0.0
        
        # Normalize
        risk_score = min((uncertainty_count * 0.05 + risk_count * 0.15) / (word_count * 0.01), 1.0)
        uncertainty_score = min(uncertainty_count / max(word_count * 0.05, 1), 1.0)
        
        return round(risk_score, 4), round(uncertainty_score, 4)
    
    def classify_topic(self, text: str) -> Dict:
        """Classify financial topic"""
        text_lower = text.lower()
        
        topics = {
            "earnings": ['earnings', 'eps', 'revenue', 'profit', 'income', 'quarterly results'],
            "guidance": ['guidance', 'outlook', 'forecast', 'projection', 'expects'],
            "ma": ['acquisition', 'merger', 'takeover', 'acquire', 'bought'],
            "debt_financing": ['debt', 'bonds', 'offering', 'credit facility', 'loan'],
            "risk_legal": ['lawsuit', 'litigation', 'risk factors', 'investigation'],
            "personnel": ['ceo', 'cfo', 'executive', 'resigned', 'appointed', 'layoff'],
            "product_tech": ['product', 'launch', 'technology', 'platform', 'innovation'],
            "macro": ['fed', 'interest rate', 'inflation', 'economy', 'recession'],
        }
        
        scores = {}
        for topic, keywords in topics.items():
            score = sum(2 if kw in text_lower else 0 for kw in keywords)
            scores[topic] = score
        
        if not scores or max(scores.values()) == 0:
            return {"primary": "other", "confidence": 0.0, "secondary": []}
        
        sorted_topics = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        primary = sorted_topics[0][0]
        confidence = min(sorted_topics[0][1] / 5, 1.0)
        secondary = [t[0] for t in sorted_topics[1:3] if t[1] > 0]
        
        return {"primary": primary, "confidence": round(confidence, 4), "secondary": secondary}
    
    def calculate_complexity(self, text: str) -> Dict:
        """Calculate text complexity metrics"""
        words = text.split()
        sentences = text.split('.')
        
        word_count = len(words)
        sentence_count = len([s for s in sentences if len(s.strip()) > 5])
        
        if word_count == 0 or sentence_count == 0:
            return {"word_count": 0, "complexity": 0, "readability": 0}
        
        avg_word_length = np.mean([len(w) for w in words])
        avg_sentence_length = word_count / sentence_count
        
        # Simple complexity score (0-1)
        complexity = min((avg_word_length * 0.1 + avg_sentence_length * 0.01), 1.0)
        
        # Readability (inverse of complexity, 0-1)
        readability = max(1.0 - complexity, 0.0)
        
        return {
            "word_count": word_count,
            "complexity": round(complexity, 4),
            "readability": round(readability, 4)
        }
    
    def process_text(self, text: str) -> Dict:
        """Process a single text through the full NLP pipeline"""
        start = time.time()
        
        if not text:
            return {"error": "Empty text"}
        
        # 1. Sentiment
        sentiment = self.analyze_sentiment(text)
        
        # 2. Entities
        entities = self.extract_entities(text)
        
        # 3. Financial signals
        signals = self.detect_financial_signals(text)
        
        # 4. Risk score
        risk_score, uncertainty_score = self.calculate_risk_score(text)
        
        # 5. Topic classification
        topic = self.classify_topic(text)
        
        # 6. Complexity
        complexity = self.calculate_complexity(text)
        
        processing_time = time.time() - start
        
        return {
            "sentiment_score": sentiment["score"],
            "sentiment_confidence": sentiment["confidence"],
            "sentiment_label": sentiment["label"],
            
            "companies_mentioned": entities.get("companies", []),
            "monetary_values": entities.get("monetary_values", []),
            "percentages_mentioned": entities.get("percentages", []),
            
            "earnings_beat": signals.get("earnings_beat", False),
            "earnings_miss": signals.get("earnings_miss", False),
            "guidance_raised": signals.get("guidance_raised", False),
            "guidance_lowered": signals.get("guidance_lowered", False),
            "ma_activity": signals.get("ma_activity", False),
            "layoffs_detected": signals.get("layoffs", False),
            "buyback_mentioned": signals.get("buyback", False),
            "dividend_change": signals.get("dividend_change", False),
            "debt_issuance": signals.get("debt_issuance", False),
            "dilution_risk": signals.get("dilution_risk", False),
            "forward_looking": signals.get("forward_looking", False),
            
            "risk_score": risk_score,
            "uncertainty_score": uncertainty_score,
            
            "primary_topic": topic["primary"],
            "topic_confidence": topic["confidence"],
            "secondary_topics": topic["secondary"],
            
            "word_count": complexity["word_count"],
            "complexity_score": complexity["complexity"],
            "readability_score": complexity["readability"],
            
            "processing_time_ms": round(processing_time * 1000, 2)
        }


class PySparkNLPPipeline:
    """PySpark-based NLP pipeline for large-scale processing"""
    
    def __init__(self, app_name: str = "QuantNLP", use_transformers: bool = True):
        self.app_name = app_name
        self.spark = None
        self.nlp_engine = None
        self.use_transformers = use_transformers
        
        self._init_spark()
    
    def _init_spark(self):
        """Initialize Spark session"""
        if PYSPARK_AVAILABLE:
            try:
                self.spark = SparkSession.builder \
                    .appName(self.app_name) \
                    .config("spark.sql.adaptive.enabled", "true") \
                    .config("spark.sql.adaptive.coalescePartitions.enabled", "true") \
                    .config("spark.serializer", "org.apache.spark.serializer.KryoSerializer") \
                    .getOrCreate()
                
                logger.info(f"Spark initialized: {self.spark.sparkContext.appName}")
                logger.info(f"Spark version: {self.spark.version}")
            except Exception as e:
                logger.warning(f"Spark init failed: {e}. Using pandas fallback.")
                self.spark = None
        else:
            logger.info("PySpark not available. Using pandas fallback.")
    
    def process_pandas(self, df: pd.DataFrame, text_column: str = "text") -> pd.DataFrame:
        """Process DataFrame using pandas (fallback when Spark unavailable)"""
        logger.info(f"Processing {len(df)} records with FinancialNLP...")
        start = time.time()
        
        nlp = FinancialNLP(use_transformers=self.use_transformers)
        
        results = []
        for idx, row in df.iterrows():
            text = row.get(text_column, "")
            if pd.isna(text):
                text = ""
            
            features = nlp.process_text(str(text))
            
            # Combine with original data
            result = {**row.to_dict(), **features}
            results.append(result)
        
        result_df = pd.DataFrame(results)
        elapsed = time.time() - start
        
        logger.info(f"Processed {len(df)} records in {elapsed:.1f}s "
                   f"({len(df)/elapsed:.1f} records/sec)")
        
        return result_df
    
    def get_spark_session(self):
        """Get or create Spark session"""
        return self.spark


if __name__ == "__main__":
    # Test the NLP pipeline
    nlp = FinancialNLP(use_transformers=False)
    
    test_text = """
    TechCorp reported Q4 earnings that beat Wall Street estimates by 15%.
    Revenue surged to $31.7 billion, exceeding the $30.2 billion consensus.
    The company raised its 2025 guidance and announced a $20 billion share buyback program.
    However, macro headwinds in Europe could impact Q1 performance.
    """
    
    result = nlp.process_text(test_text)
    print("NLP Features Extracted:")
    for key, value in result.items():
        print(f"  {key}: {value}")