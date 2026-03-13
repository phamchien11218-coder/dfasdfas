"""
Configuration for Fibonacci Trading Bot.
Loads from .env file if available.
"""
import os
from typing import List, Dict
from dotenv import load_dotenv

# Load .env file if exists
load_dotenv()

# API Keys - Load from .env (ollama.com/settings/keys)
OLLAMA_API_KEY = os.getenv('OLLAMA_API_KEY', '')
# Note: When using api_key_manager.py, it reads OLLAMA_API_KEYS from .env

# Trading Configuration - Skip XAUUSD (not available on ccxt)
SYMBOLS: List[str] = ["BTC/USD", "ETH/USD"]
TIMEFRAME: str = "1m"
LOOKBACK_CANDLES: int = 1000  # For backtest data

# Risk Management
RISK_PER_TRADE: float = 0.30  # 30% account risk per trade
INITIAL_CAPITAL: float = 100000.0  # Starting capital for backtest ($100k for BTC/ETH)

# Fibonacci Settings
FIB_LEVELS: List[float] = [0, 0.236, 0.382, 0.5, 0.618, 1]
ZONE_ENTRY_PCT: float = 0.7  # 70% retracement in zone
REJECTION_THRESHOLD: float = 0.0005  # 0.05% threshold
MIN_REJECTION_ATTEMPTS: int = 1  # Minimum 1 failed attempt to mark rejection

# Swing Detection
SWING_LOOKBACK: int = 20  # Candles to look back for swing points

# AI Stop Loss
AI_MAX_RETRIES: int = 3
AI_TIMEOUT: int = 60  # seconds - increased for reliability
AI_CACHE_FILE: str = "ai_sl_cache.json"

# CCXT Exchange Configuration
EXCHANGE_CONFIG: Dict = {
    "enableRateLimit": True,
    "options": {
        "defaultType": "spot",
        "adjustForRateLimit": True
    }
}

# For XAUUSD, use a forex-compatible exchange (forex.com)
# For crypto, use Binance
EXCHANGE_SYMBOLS: Dict[str, str] = {
    "XAUUSD": "forexcom",  # Forex.com for gold
    "BTC/USD": "binance",
    "ETH/USD": "binance"
}

# Backtest Settings
COMMISSION: float = 0.001  # 0.1%
SLIPPAGE: float = 0.0005  # 0.05%

# Plotting
PLOT_THEME: str = "plotly_dark"
SAVE_PLOTS: bool = True
PLOT_DIR: str = "plots"

# Premium/Discount settings
PREMIUM_DISCOUNT_LOOKBACK = 20  # Lookback for VWAP/reference calculation
MAX_PREMIUM_PCT = 0.002  # 0.2% max premium allowed for entry
MIN_DISCOUNT_PCT = 0.001  # 0.1% min discount preferred
