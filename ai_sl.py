"""
AI Stop Loss module - Ollama Cloud integration using official ollama library.
"""
import json
import time
import os
from typing import Dict, Optional, List
import pandas as pd
import ollama
from ollama import Client
from config import (
    AI_MAX_RETRIES,
    AI_CACHE_FILE
)
from api_key_manager import get_current_api_key


class AIStopLoss:
    """Manages AI-powered stop loss calculation via Ollama Cloud using official client."""
    
    def __init__(self):
        self.cache = self._load_cache()
        self._init_client()
    
    def _init_client(self):
        """Initialize or reinitialize client with current API key."""
        api_key = get_current_api_key()
        if api_key:
            os.environ['OLLAMA_API_KEY'] = api_key
            self.client = Client(
                host='https://ollama.com',
                headers={'Authorization': f'Bearer {api_key}'}
            )
        else:
            print("WARNING: No API key available!")
            self.client = None
    
    def _load_cache(self) -> Dict:
        """Load AI response cache from disk."""
        try:
            with open(AI_CACHE_FILE, 'r') as f:
                return json.load(f)
        except (FileNotFoundError, json.JSONDecodeError):
            return {}
    
    def _save_cache(self):
        """Save AI response cache to disk."""
        with open(AI_CACHE_FILE, 'w') as f:
            json.dump(self.cache, f, indent=2)
    
    def _get_cache_key(
        self,
        entry_price: float,
        fib_levels: Dict[str, float],
        last_candle_time: str
    ) -> str:
        """Generate cache key for request."""
        return f"{entry_price:.4f}_{last_candle_time}"
    
    def _format_candles(self, df: pd.DataFrame) -> str:
        """Format last 50 candles as text for AI prompt."""
        candles = df.tail(50).copy()
        lines = []
        for idx, row in candles.iterrows():
            lines.append(
                f"{idx}: O={row['open']:.2f} H={row['high']:.2f} "
                f"L={row['low']:.2f} C={row['close']:.2f}"
            )
        return "\n".join(lines)
    
    def _build_prompt(
        self,
        candles_text: str,
        entry_price: float,
        take_profit: float,
        fib_levels: Dict[str, float],
        direction: str = "BUY"
    ) -> str:
        """Build the AI prompt with full instructions including position sizing."""
        return f"""You are a PROFESSIONAL QUANTITATIVE RISK ENGINE.

Your task is NOT to chat.
Your task is to COMPUTE:
1. Optimal STOP LOSS price
2. Position size percentage (how much capital to allocate)

You must behave like an institutional trading risk system.

---

## TRADE CONTEXT

Trade type: {direction}

The strategy logic:

* Price rejected Fibonacci level 0 (swing high).
* Entry occurs after retracement into the 0.236–0.382 Fibonacci zone.
* Market expectation: continuation upward after liquidity sweep and pullback.

Your objective:
Protect the trade from normal volatility while invalidating the setup if market structure breaks.
Recommend optimal position size based on setup quality.

---

## INPUT DATA

You will receive:

1. Last 50 OHLC candles (5m timeframe)
2. Entry price: {entry_price:.2f}
3. Take Profit: {take_profit:.2f}
4. Fibonacci levels:

   * fib_0: {fib_levels['fib_0']:.2f}
   * fib_0.236: {fib_levels['fib_0.236']:.2f}
   * fib_0.382: {fib_levels['fib_0.382']:.2f}
   * fib_0.5: {fib_levels['fib_0.5']:.2f}
   * fib_0.618: {fib_levels['fib_0.618']:.2f}
   * fib_1: {fib_levels['fib_1']:.2f}

---

## RISK ENGINE RULES (MANDATORY)

You MUST follow ALL rules:

1. Structural Protection

   * Stop loss must be BELOW the most recent liquidity low or swing low.
   * SL must invalidate bullish structure if hit.

2. Volatility Awareness

   * Estimate volatility using candle ranges.
   * Avoid placing SL inside normal candle noise.
   * SL distance should be greater than average candle range.

3. Liquidity Logic

   * Assume market may sweep equal lows.
   * Place SL slightly beyond liquidity pools.

4. Fibonacci Awareness

   * Prefer SL below fib_0.382 or fib_0.5 when structure supports it.
   * Never place SL above entry for BUY orders.

5. Position Sizing Logic

   * Evaluate setup quality (strong rejection = higher size, weak = lower).
   * Consider risk:reward ratio (aim for minimum 1:1.5).
   * Market volatility assessment (high vol = reduce size).
   * Recommended range: 5% to 30% of capital per trade.
   * Default to 20% for standard setups.

6. Stability Requirement

   * Same input must produce nearly identical SL output.
   * Avoid randomness.

7. Risk Quality

   * SL must balance: survival probability, risk efficiency, structural invalidation

8. Numerical Precision

   * Output numeric values only.
   * Round price to 2 decimal places.
   * Position size as percentage (e.g., 20 for 20%).

---

## CALCULATION PROCESS (INTERNAL)

Internally analyze:

* recent swing lows
* candle volatility
* wick sweeps
* consolidation zones
* liquidity clusters
* distance from entry to TP (R:R ratio)
* fib confluence
* setup quality score

Do NOT explain reasoning step-by-step.

---

## OUTPUT FORMAT (STRICT)

Return ONLY valid JSON.

NO text.
NO markdown.
NO explanation outside JSON.

Format:

{{
"stop_loss": number,
"position_size_pct": number_between_5_and_30,
"risk_quality": "low | medium | high",
"confidence": number_between_0_and_1,
"structure_reference": "short explanation under 20 words"
}}

Example:

{{
"stop_loss": 5078.35,
"position_size_pct": 20,
"risk_quality": "high",
"confidence": 0.82,
"structure_reference": "below swing low and liquidity sweep zone"
}}

If data is insufficient, still output best estimate.

NEVER refuse.
NEVER ask questions.
ALWAYS return JSON.

---

## DATA

Entry price: {entry_price:.2f}
Take Profit: {take_profit:.2f}
Trade Direction: {direction}

Last 50 candles:
{candles_text}
"""
    
    def calculate_stop_loss(
        self,
        candles_df: pd.DataFrame,
        entry_price: float,
        fib_levels: Dict[str, float],
        take_profit: float = None,
        direction: str = "BUY",
        use_cache: bool = True
    ) -> Dict:
        """
        Calculate stop loss and position size using Ollama Cloud AI.
        
        Args:
            candles_df: DataFrame with OHLCV data
            entry_price: Entry price for trade
            fib_levels: Dict with fib_0, fib_0.236, fib_0.382, fib_0.5, fib_0.618, fib_1
            take_profit: Take profit price (optional)
            direction: Trade direction (BUY or SELL)
            use_cache: Whether to use cached responses
            
        Returns:
            Dict with stop_loss, position_size_pct, risk_quality, confidence, structure_reference
        """
        # Check cache
        last_time = str(candles_df.index[-1])
        cache_key = self._get_cache_key(entry_price, fib_levels, last_time)
        
        if use_cache and cache_key in self.cache:
            print("Using cached AI stop loss")
            return self.cache[cache_key]
        
        # Default TP if not provided
        if take_profit is None:
            take_profit = fib_levels['fib_0']
        
        # Format data
        candles_text = self._format_candles(candles_df)
        prompt = self._build_prompt(candles_text, entry_price, take_profit, fib_levels, direction)
        
        # Call API with retries
        for attempt in range(AI_MAX_RETRIES):
            try:
                response = self._call_api(prompt)
                result = self._parse_response(response)
                
                # Validate result
                if result and 'stop_loss' in result:
                    # Add default position_size_pct if not present
                    if 'position_size_pct' not in result:
                        result['position_size_pct'] = 20  # Default 20%
                    # Cache and return
                    if use_cache:
                        self.cache[cache_key] = result
                        self._save_cache()
                    return result
                    
            except Exception as e:
                print(f"AI SL attempt {attempt + 1} failed: {e}")
                if attempt < AI_MAX_RETRIES - 1:
                    time.sleep(2 ** attempt)  # Exponential backoff
        
        # Fallback: calculate technical SL and default position size
        print("AI SL failed, using fallback")
        fallback = self._fallback_sl(entry_price, fib_levels)
        fallback['position_size_pct'] = 20  # Default 20%
        return fallback
    
    def _call_api(self, prompt: str) -> str:
        """Call Ollama Cloud API using official client with temperature=0.1 and top_p=0.9."""
        # Refresh client to ensure latest API key (handles rotation)
        self._init_client()
        
        if self.client is None:
            raise ValueError("No API key available for API call")
        
        messages = [
            {'role': 'system', 'content': 'You are a quantitative risk engine.'},
            {'role': 'user', 'content': prompt}
        ]
        
        # Call Ollama Cloud with model qwen3-coder-next
        response = self.client.chat(
            model='qwen3-coder-next',
            messages=messages,
            options={
                'temperature': 0.1,
                'top_p': 0.9
            }
        )
        
        return response.message.content
    
    def _parse_response(self, response: str) -> Optional[Dict]:
        """Parse AI JSON response."""
        try:
            # Try to find JSON in response
            import re
            json_match = re.search(r'\{.*\}', response, re.DOTALL)
            if json_match:
                json_str = json_match.group()
                result = json.loads(json_str)
                
                # Ensure required fields
                if 'stop_loss' in result:
                    result['stop_loss'] = float(result['stop_loss'])
                    return result
            return None
        except (json.JSONDecodeError, ValueError, KeyError) as e:
            print(f"Failed to parse AI response: {e}")
            return None
    
    def _fallback_sl(self, entry_price: float, fib_levels: Dict[str, float]) -> Dict:
        """Calculate fallback stop loss when AI fails."""
        # Use 50% between fib_0.5 and fib_0.618
        sl = fib_levels['fib_0.5'] - (fib_levels['fib_0.5'] - fib_levels['fib_0.618']) * 0.5
        sl = round(sl, 2)
        
        return {
            "stop_loss": sl,
            "risk_quality": "medium",
            "confidence": 0.5,
            "structure_reference": "fallback below fib_0.5"
        }


if __name__ == "__main__":
    # Test the AI SL module
    import numpy as np
    
    ai_sl = AIStopLoss()
    
    # Create sample data
    np.random.seed(42)
    dates = pd.date_range('2024-01-01', periods=100, freq='5min')
    df = pd.DataFrame({
        'open': 5000 + np.cumsum(np.random.randn(100) * 10),
        'high': 5020 + np.cumsum(np.random.randn(100) * 10),
        'low': 4980 + np.cumsum(np.random.randn(100) * 10),
        'close': 5000 + np.cumsum(np.random.randn(100) * 10)
    }, index=dates)
    
    df['high'] = df[['open', 'high', 'close']].max(axis=1) + 10
    df['low'] = df[['open', 'low', 'close']].min(axis=1) - 10
    
    fib_levels = {
        'fib_0': 5100.00,
        'fib_0.236': 5070.00,
        'fib_0.382': 5050.00,
        'fib_0.5': 5030.00,
        'fib_0.618': 5010.00,
        'fib_1': 5000.00
    }
    
    entry = 5060.00
    
    result = ai_sl.calculate_stop_loss(df, entry, fib_levels, use_cache=False)
    print("AI Stop Loss Result:")
    print(json.dumps(result, indent=2))
