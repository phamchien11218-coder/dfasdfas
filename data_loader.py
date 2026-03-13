"""
Data Loader module for fetching OHLCV data using CCXT.
"""
import os
import json
from typing import Optional, List
from datetime import datetime
import pandas as pd
import ccxt
from config import (
    TIMEFRAME,
    EXCHANGE_CONFIG,
    EXCHANGE_SYMBOLS,
    LOOKBACK_CANDLES
)


class DataLoader:
    """Handles fetching and caching OHLCV data from exchanges."""
    
    def __init__(self, cache_dir: str = "data_cache"):
        self.cache_dir = cache_dir
        os.makedirs(cache_dir, exist_ok=True)
        self.exchanges = {}
    
    def _get_exchange(self, symbol: str):
        """Get or create exchange instance for symbol."""
        exchange_id = EXCHANGE_SYMBOLS.get(symbol, "binance")
        
        if exchange_id not in self.exchanges:
            exchange_class = getattr(ccxt, exchange_id)
            self.exchanges[exchange_id] = exchange_class(EXCHANGE_CONFIG)
        
        return self.exchanges[exchange_id]
    
    def _get_cache_path(self, symbol: str, timeframe: str) -> str:
        """Generate cache file path."""
        safe_symbol = symbol.replace("/", "_")
        return os.path.join(self.cache_dir, f"{safe_symbol}_{timeframe}.csv")
    
    def _load_cached(self, symbol: str, timeframe: str) -> Optional[pd.DataFrame]:
        """Load data from cache if available."""
        cache_path = self._get_cache_path(symbol, timeframe)
        if os.path.exists(cache_path):
            df = pd.read_csv(cache_path, index_col=0, parse_dates=True)
            return df
        return None
    
    def _save_to_cache(self, df: pd.DataFrame, symbol: str, timeframe: str):
        """Save data to cache."""
        cache_path = self._get_cache_path(symbol, timeframe)
        df.to_csv(cache_path)
    
    def fetch_ohlcv(
        self,
        symbol: str,
        timeframe: str = TIMEFRAME,
        limit: int = LOOKBACK_CANDLES,
        use_cache: bool = True
    ) -> pd.DataFrame:
        """
        Fetch OHLCV data from exchange.
        
        Args:
            symbol: Trading pair (e.g., "BTC/USD", "XAUUSD")
            timeframe: Candle timeframe (default: 5m)
            limit: Number of candles to fetch
            use_cache: Whether to use cached data
            
        Returns:
            DataFrame with columns: timestamp, open, high, low, close, volume
        """
        if use_cache:
            cached_df = self._load_cached(symbol, timeframe)
            if cached_df is not None and len(cached_df) >= limit:
                return cached_df.tail(limit).copy()
        
        exchange = self._get_exchange(symbol)
        
        # Normalize symbol for exchange
        if symbol == "XAUUSD":
            market_symbol = "XAU/USD"  # Adjust based on exchange
        else:
            market_symbol = symbol
        
        # Fetch data
        ohlcv = exchange.fetch_ohlcv(market_symbol, timeframe, limit=limit)
        
        # Convert to DataFrame
        df = pd.DataFrame(
            ohlcv,
            columns=['timestamp', 'open', 'high', 'low', 'close', 'volume']
        )
        
        # Convert timestamp to datetime
        df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
        df.set_index('timestamp', inplace=True)
        
        # Ensure numeric types
        for col in ['open', 'high', 'low', 'close', 'volume']:
            df[col] = pd.to_numeric(df[col], errors='coerce')
        
        # Save to cache
        if use_cache:
            self._save_to_cache(df, symbol, timeframe)
        
        return df
    
    def fetch_multiple(
        self,
        symbols: List[str],
        timeframe: str = TIMEFRAME,
        limit: int = LOOKBACK_CANDLES
    ) -> dict:
        """
        Fetch data for multiple symbols.
        
        Returns:
            Dict mapping symbol to DataFrame
        """
        data = {}
        for symbol in symbols:
            try:
                df = self.fetch_ohlcv(symbol, timeframe, limit)
                data[symbol] = df
                print(f"Fetched {len(df)} candles for {symbol}")
            except Exception as e:
                print(f"Error fetching {symbol}: {e}")
                data[symbol] = None
        return data
    
    def clear_cache(self):
        """Clear all cached data."""
        import shutil
        if os.path.exists(self.cache_dir):
            shutil.rmtree(self.cache_dir)
        os.makedirs(self.cache_dir, exist_ok=True)


if __name__ == "__main__":
    # Test the data loader
    loader = DataLoader()
    df = loader.fetch_ohlcv("BTC/USD", limit=100)
    print(df.head())
    print(f"\nData shape: {df.shape}")
    print(f"Date range: {df.index[0]} to {df.index[-1]}")
