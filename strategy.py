"""
Strategy module - Fibonacci rejection detection and signal generation.
"""
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
import pandas as pd
import numpy as np
from config import (
    FIB_LEVELS,
    ZONE_ENTRY_PCT,
    REJECTION_THRESHOLD,
    MIN_REJECTION_ATTEMPTS,
    SWING_LOOKBACK
)

# Premium/Discount settings
PREMIUM_DISCOUNT_LOOKBACK = 20  # Lookback for VWAP/reference calculation
MAX_PREMIUM_PCT = 0.002  # 0.2% max premium allowed for entry
MIN_DISCOUNT_PCT = 0.001  # 0.1% min discount preferred


@dataclass
class TradeSignal:
    """Represents a trade signal with entry, SL, TP, and AI position size."""
    timestamp: pd.Timestamp
    entry_price: float
    stop_loss: float
    take_profit: float
    position_size: float  # Now stores AI position_size_pct (e.g., 20 for 20%)
    fib_levels: Dict[str, float]
    swing_high: float
    swing_low: float
    direction: str = "BUY"
    risk_quality: str = "medium"  # AI risk quality assessment
    confidence: float = 0.5  # AI confidence level
    
    def risk_reward(self) -> float:
        """Calculate risk-reward ratio."""
        risk = abs(self.entry_price - self.stop_loss)
        reward = abs(self.take_profit - self.entry_price)
        return reward / risk if risk > 0 else 0


class FibonacciStrategy:
    """
    Fibonacci rejection trading strategy.
    
    Detects swing moves, calculates Fibonacci levels,
    identifies rejections at level 0, and generates buy signals.
    """
    
    def __init__(
        self,
        swing_lookback: int = SWING_LOOKBACK,
        rejection_threshold: float = REJECTION_THRESHOLD,
        min_rejection_attempts: int = MIN_REJECTION_ATTEMPTS,
        zone_entry_pct: float = ZONE_ENTRY_PCT
    ):
        self.swing_lookback = swing_lookback
        self.rejection_threshold = rejection_threshold
        self.min_rejection_attempts = min_rejection_attempts
        self.zone_entry_pct = zone_entry_pct
    
    def detect_swing_points(self, df: pd.DataFrame) -> Tuple[Optional[float], Optional[float]]:
        """
        Detect recent swing high and swing low.
        For BUY setup: swing high first, then swing low after (down move).
        
        Args:
            df: OHLCV DataFrame
            
        Returns:
            Tuple of (swing_high, swing_low) or (None, None) if not found
        """
        if len(df) < self.swing_lookback:
            return None, None
        
        recent = df.tail(self.swing_lookback)
        
        # Find swing high (highest high)
        swing_high = recent['high'].max()
        swing_high_idx = recent['high'].idxmax()
        
        # Find swing low AFTER swing high (must be chronologically later for down move)
        post_high = recent.loc[swing_high_idx:]
        if len(post_high) < 3:
            return None, None
        
        swing_low = post_high['low'].min()
        swing_low_idx = post_high['low'].idxmin()
        
        # Validate: swing high must be AFTER swing low chronologically (for our logic)
        # Actually for rejection at high: we need high first, then low after (down move)
        if swing_high_idx >= swing_low_idx:
            # Not a valid down move pattern
            return None, None
        
        # Ensure swing_high > swing_low (proper down move)
        if swing_high <= swing_low:
            return None, None
            
        return swing_high, swing_low
    
    def calculate_fibonacci(
        self,
        swing_high: float,
        swing_low: float
    ) -> Dict[str, float]:
        """
        Calculate Fibonacci levels from swing high to swing low.
        
        Point 0 = swing high (recent)
        Point 1 = swing low
        
        Returns:
            Dict with fib_0, fib_0.236, fib_0.382, fib_0.5, fib_0.618, fib_1
        """
        range_size = swing_high - swing_low
        
        fib_levels = {}
        for level in FIB_LEVELS:
            if level == 0:
                fib_levels[f'fib_{level}'] = swing_high
            elif level == 1:
                fib_levels[f'fib_{level}'] = swing_low
            else:
                # For retracement: subtract from swing high
                fib_levels[f'fib_{level}'] = swing_high - (range_size * level)
        
        return fib_levels
    
    def check_rejection(
        self,
        df: pd.DataFrame,
        fib_0: float,
        lookback: int = 20
    ) -> Tuple[bool, int]:
        """
        Check if price failed to break fib_0 level multiple times.
        
        Rejection criteria:
        - Wick touches or comes within 0.05% of fib_0
        - Candle closes below fib_0
        
        Args:
            df: OHLCV DataFrame
            fib_0: The 0 level (swing high) to test
            lookback: Number of candles to check for rejection
            
        Returns:
            Tuple of (is_rejected, num_attempts)
        """
        recent = df.tail(lookback)
        threshold_price = fib_0 * (1 - self.rejection_threshold)
        
        rejection_count = 0
        
        for idx, row in recent.iterrows():
            # Check if wick touched or came within threshold of fib_0
            wick_touched = row['high'] >= threshold_price
            
            # Check if candle closed below fib_0
            closed_below = row['close'] < fib_0
            
            if wick_touched and closed_below:
                rejection_count += 1
        
        is_rejected = rejection_count >= self.min_rejection_attempts
        return is_rejected, rejection_count
    
    def calculate_entry_price(
        self,
        fib_0236: float,
        fib_0382: float
    ) -> float:
        """
        Calculate entry price at 70% retracement within the zone.
        
        Buy zone: between fib_0.236 and fib_0.382
        Entry: 70% of the way from zone_high (fib_0.236) to zone_low (fib_0.382)
        
        Actually, lower price means deeper retracement, so:
        - zone_high = fib_0.236 (higher price, less retracement)
        - zone_low = fib_0.382 (lower price, more retracement)
        - entry at 70% from high towards low
        """
        zone_high = fib_0236
        zone_low = fib_0382
        
        # 70% retracement into the zone (from high towards low)
        entry_price = zone_high - (zone_high - zone_low) * self.zone_entry_pct
        
        return round(entry_price, 2)
    
    def find_entry_candle(
        self,
        df: pd.DataFrame,
        entry_price: float,
        from_idx: int
    ) -> Optional[pd.Timestamp]:
        """
        Find candle where price touches the entry level.
        
        Args:
            df: OHLCV DataFrame
            entry_price: Target entry price
            from_idx: Index to start looking from
            
        Returns:
            Timestamp of entry candle or None
        """
        if from_idx >= len(df):
            return None
        
        future = df.iloc[from_idx:]
        
        for idx, row in future.iterrows():
            # Entry triggered if low touches or goes below entry price
            # and close is near entry (confirms it's a real touch, not gap)
            if row['low'] <= entry_price:
                return idx
        
        return None
    
    def generate_signals(
        self,
        df: pd.DataFrame,
        stop_loss_func = None,
        check_premium_discount: bool = True,
        require_logic_check: bool = True
    ) -> List[TradeSignal]:
        """
        Generate all trade signals from the DataFrame.
        
        Args:
            df: OHLCV DataFrame
            stop_loss_func: Function to calculate stop loss (receives candles, entry, fib_levels)
            check_premium_discount: Whether to check premium/discount before entry
            require_logic_check: Whether to validate technical logic before AI SL
            
        Returns:
            List of TradeSignal objects
        """
        signals = []
        i = self.swing_lookback
        
        while i < len(df) - 20:  # Leave room for entry detection
            window = df.iloc[:i]
            
            # Detect swing points
            swing_high, swing_low = self.detect_swing_points(window)
            
            if swing_high is None or swing_low is None:
                i += 1
                continue
            
            # Calculate Fibonacci levels
            fib_levels = self.calculate_fibonacci(swing_high, swing_low)
            
            # Check for rejection at fib_0
            is_rejected, attempts = self.check_rejection(window, fib_levels['fib_0'])
            
            if not is_rejected:
                i += 1
                continue
            
            # Calculate entry price
            entry_price = self.calculate_entry_price(
                fib_levels['fib_0.236'],
                fib_levels['fib_0.382']
            )
            
            # Check premium/discount timing
            if check_premium_discount:
                should_enter, timing_info = self.check_entry_timing(window, entry_price)
                if not should_enter:
                    i += 1
                    continue
            
            # Find entry candle
            entry_time = self.find_entry_candle(df, entry_price, i)
            
            if entry_time is None:
                i += 1
                continue
            
            # Calculate stop loss and position size via AI
            stop_loss = None
            position_size_pct = 20  # Default
            risk_quality = "medium"
            confidence = 0.5
            
            if stop_loss_func:
                candles_for_sl = df.loc[:entry_time].tail(50)
                sl_result = stop_loss_func(
                    candles_for_sl, 
                    entry_price, 
                    fib_levels,
                    take_profit=fib_levels['fib_0'],
                    direction="BUY"
                )
                stop_loss = sl_result['stop_loss']
                position_size_pct = sl_result.get('position_size_pct', 20)
                risk_quality = sl_result.get('risk_quality', 'medium')
                confidence = sl_result.get('confidence', 0.5)
                
                # VALIDATE: Ensure SL < entry_price for BUY order
                if stop_loss >= entry_price:
                    print(f"  AI SL {stop_loss:.2f} >= entry {entry_price:.2f}, using fallback")
                    stop_loss = self._calculate_fallback_sl(entry_price, fib_levels)
            else:
                # Fallback: below fib_0.5
                stop_loss = self._calculate_fallback_sl(entry_price, fib_levels)
            
            # Final safety check: SL must be below entry with minimum distance
            min_sl_distance = entry_price * 0.002  # 0.2% minimum
            if stop_loss >= entry_price - min_sl_distance:
                stop_loss = entry_price * 0.995  # 0.5% below entry
            
            # Take profit at fib_0 (swing high)
            take_profit = fib_levels['fib_0']
            
            signal = TradeSignal(
                timestamp=entry_time,
                entry_price=entry_price,
                stop_loss=stop_loss,
                take_profit=take_profit,
                position_size=position_size_pct,  # AI position size %
                fib_levels=fib_levels,
                swing_high=swing_high,
                swing_low=swing_low,
                risk_quality=risk_quality,
                confidence=confidence
            )
            
            signals.append(signal)
            
            # Move past this trade
            i = df.index.get_loc(entry_time) + 20
        
        return signals
    
    def _validate_logic_for_sl(
        self,
        candles_df: pd.DataFrame,
        entry_price: float,
        fib_levels: Dict[str, float]
    ) -> bool:
        """
        Validate technical logic before calling AI for stop loss.
        
        Logic checks:
        1. Entry price is in valid zone (between fib_0.236 and fib_0.382)
        2. Recent price action shows valid structure
        3. SL distance would be reasonable (not too tight)
        
        Args:
            candles_df: DataFrame with last 50 candles
            entry_price: Entry price
            fib_levels: Fibonacci levels dict
            
        Returns:
            True if logic is valid for AI SL, False to use fallback
        """
        # Check 1: Entry in valid zone
        zone_high = fib_levels['fib_0.236']
        zone_low = fib_levels['fib_0.382']
        
        if not (zone_low <= entry_price <= zone_high):
            return False
        
        # Check 2: Valid structure (recent low below entry)
        recent_low = candles_df['low'].tail(10).min()
        if recent_low > entry_price * 0.995:  # No recent test of lower levels
            return False
        
        # Check 3: Reasonable volatility for SL placement
        avg_range = (candles_df['high'] - candles_df['low']).mean()
        potential_sl = fib_levels['fib_0.5']
        sl_distance = abs(entry_price - potential_sl)
        
        if sl_distance < avg_range * 1.5:  # SL too tight
            return False
        
        return True
    
    def _calculate_fallback_sl(self, entry_price: float, fib_levels: Dict[str, float]) -> float:
        """
        Calculate fallback stop loss for BUY order.
        For buy: SL must be BELOW entry price.
        Use fib_0.618 or fib_1 (lower than entry) with buffer.
        """
        # For buy orders, SL must be < entry
        # fib_1 is the lowest point (swing low)
        # fib_0.618 is also below entry
        
        sl_candidate = fib_levels['fib_1']  # Use swing low as base
        
        # Add small buffer below swing low
        buffer = abs(entry_price - sl_candidate) * 0.1
        stop_loss = sl_candidate - buffer
        
        # Safety: ensure SL is well below entry (at least 0.5%)
        min_sl_distance = entry_price * 0.005  # 0.5%
        if entry_price - stop_loss < min_sl_distance:
            stop_loss = entry_price - min_sl_distance
            
        # Final safety: ensure below entry
        if stop_loss >= entry_price:
            stop_loss = entry_price * 0.99  # 1% below entry
            
        return round(stop_loss, 2)
    
    def add_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add strategy indicators to DataFrame for visualization.
        
        Returns:
            DataFrame with added columns for swing detection and fib levels
        """
        df = df.copy()
        
        # Mark swing points (simplified)
        df['is_swing_high'] = df['high'] == df['high'].rolling(
            window=self.swing_lookback, center=True
        ).max()
        
        df['is_swing_low'] = df['low'] == df['low'].rolling(
            window=self.swing_lookback, center=True
        ).min()
        
        # Calculate VWAP for premium/discount
        df['vwap'] = self._calculate_vwap(df)
        
        return df
    
    def _calculate_vwap(self, df: pd.DataFrame) -> pd.Series:
        """
        Calculate VWAP (Volume Weighted Average Price) for premium/discount reference.
        
        Args:
            df: OHLCV DataFrame
            
        Returns:
            Series with VWAP values
        """
        typical_price = (df['high'] + df['low'] + df['close']) / 3
        volume = df.get('volume', pd.Series(1, index=df.index))
        
        # Rolling VWAP
        vwap = (typical_price * volume).rolling(window=PREMIUM_DISCOUNT_LOOKBACK).sum() / \
               volume.rolling(window=PREMIUM_DISCOUNT_LOOKBACK).sum()
        
        return vwap
    
    def calculate_premium_discount(
        self,
        df: pd.DataFrame,
        current_price: float
    ) -> Tuple[float, str]:
        """
        Calculate premium/discount relative to VWAP.
        
        Premium = price above reference (expensive - wait)
        Discount = price below reference (cheap - good entry)
        
        Args:
            df: OHLCV DataFrame
            current_price: Price to check
            
        Returns:
            Tuple of (percentage, status) where status is 'premium', 'discount', or 'fair'
        """
        vwap = self._calculate_vwap(df).iloc[-1]
        
        if pd.isna(vwap) or vwap == 0:
            return 0.0, 'fair'
        
        pct_diff = (current_price - vwap) / vwap
        
        if pct_diff > MAX_PREMIUM_PCT:
            return pct_diff, 'premium'
        elif pct_diff < -MIN_DISCOUNT_PCT:
            return pct_diff, 'discount'
        else:
            return pct_diff, 'fair'
    
    def check_entry_timing(
        self,
        df: pd.DataFrame,
        entry_price: float
    ) -> Tuple[bool, Dict]:
        """
        Check if entry timing is optimal using premium/discount logic.
        
        Args:
            df: OHLCV DataFrame
            entry_price: Proposed entry price
            
        Returns:
            Tuple of (should_enter, info_dict)
        """
        pct_diff, status = self.calculate_premium_discount(df, entry_price)
        
        info = {
            'vwap': self._calculate_vwap(df).iloc[-1],
            'price': entry_price,
            'premium_discount_pct': pct_diff * 100,
            'status': status
        }
        
        # Entry logic:
        # - DISCOUNT: Price below VWAP (good - buy cheap)
        # - FAIR: Within normal range (acceptable)
        # - PREMIUM: Price above VWAP (wait for pullback)
        
        if status == 'discount':
            return True, info
        elif status == 'fair':
            return True, info
        else:  # premium
            return False, info


if __name__ == "__main__":
    # Test the strategy
    import numpy as np
    from datetime import datetime, timedelta
    
    # Create sample data with clear swing pattern
    np.random.seed(42)
    dates = pd.date_range('2024-01-01', periods=200, freq='5min')
    
    # Create synthetic price: rise, then fall (swing high to low)
    base = 5000
    trend = np.concatenate([
        np.linspace(base, base + 200, 50),  # Rise
        np.linspace(base + 200, base, 50),   # Fall to swing low
        np.linspace(base, base + 100, 50),   # Partial recovery
        base + 100 + np.cumsum(np.random.randn(50) * 2)  # Noise
    ])
    
    df = pd.DataFrame({
        'close': trend,
        'open': trend - np.random.randn(200) * 5,
    }, index=dates)
    
    df['high'] = df[['open', 'close']].max(axis=1) + np.abs(np.random.randn(200)) * 10 + 5
    df['low'] = df[['open', 'close']].min(axis=1) - np.abs(np.random.randn(200)) * 10 - 5
    df['volume'] = np.random.randint(1000, 10000, 200)
    
    # Ensure proper ordering
    df['open'] = df[['open', 'close']].min(axis=1)
    df['close'] = df[['open', 'close', 'high']].max(axis=1)
    df['low'] = df[['low', 'open']].min(axis=1)
    
    strategy = FibonacciStrategy()
    signals = strategy.generate_signals(df)
    
    print(f"Generated {len(signals)} signals")
    for sig in signals[:3]:
        print(f"\nSignal at {sig.timestamp}:")
        print(f"  Entry: {sig.entry_price}")
        print(f"  SL: {sig.stop_loss}")
        print(f"  TP: {sig.take_profit}")
        print(f"  R:R = {sig.risk_reward():.2f}")
