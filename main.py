"""
Main entry point for Fibonacci Trading Bot.

Run backtests for XAUUSD, BTC/USD, ETH/USD using the Fibonacci rejection strategy.
"""
import os
import sys
import argparse
from datetime import datetime

from config import SYMBOLS, TIMEFRAME, LOOKBACK_CANDLES, INITIAL_CAPITAL
from data_loader import DataLoader
from backtest import BacktestEngine


def run_backtest(
    symbols: list = None,
    timeframe: str = TIMEFRAME,
    lookback: int = LOOKBACK_CANDLES,
    capital: float = INITIAL_CAPITAL,
    use_cache: bool = True,
    clear_cache: bool = False
):
    """
    Run full backtest for specified symbols.
    
    Args:
        symbols: List of symbols to test (default: from config)
        timeframe: Candle timeframe
        lookback: Number of candles to fetch
        capital: Initial capital
        use_cache: Use cached data if available
        clear_cache: Clear cache before fetching
    """
    if symbols is None:
        symbols = SYMBOLS
    
    print("="*80)
    print("FIBONACCI REJECTION TRADING BOT - BACKTEST")
    print("="*80)
    print(f"Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Symbols: {', '.join(symbols)}")
    print(f"Timeframe: {timeframe}")
    print(f"Lookback: {lookback} candles")
    print(f"Initial Capital: ${capital:,.2f}")
    print("="*80)
    
    # Initialize data loader
    loader = DataLoader()
    
    if clear_cache:
        print("\nClearing data cache...")
        loader.clear_cache()
    
    # Fetch data for all symbols
    print("\n" + "-"*80)
    print("FETCHING DATA")
    print("-"*80)
    
    data = {}
    for symbol in symbols:
        try:
            print(f"\nFetching {symbol}...")
            df = loader.fetch_ohlcv(symbol, timeframe, lookback, use_cache)
            if df is not None and len(df) > 0:
                data[symbol] = df
                print(f"  Loaded {len(df)} candles")
                print(f"  Range: {df.index[0]} to {df.index[-1]}")
            else:
                print(f"  Failed to load data for {symbol}")
        except Exception as e:
            print(f"  Error: {e}")
    
    if not data:
        print("\nERROR: No data loaded. Check your internet connection and symbols.")
        return
    
    # Run backtests
    print("\n" + "-"*80)
    print("RUNNING BACKTESTS")
    print("-"*80)
    
    engine = BacktestEngine(initial_capital=capital)
    results = engine.run_portfolio_backtest(data, save_plots=True)
    
    # Print results
    engine.print_results(results)
    
    # Save results
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_file = f"backtest_results_{timestamp}.json"
    engine.save_results(results_file)
    
    print("\n" + "="*80)
    print("BACKTEST COMPLETE")
    print("="*80)
    print(f"Results saved: {results_file}")
    print(f"Plots saved: plots/ directory")
    print("="*80)
    
    return results


def main():
    """Main entry point with command line argument support."""
    parser = argparse.ArgumentParser(
        description='Fibonacci Rejection Trading Bot - Backtest'
    )
    
    parser.add_argument(
        '--symbols',
        nargs='+',
        default=None,
        help='Symbols to test (default: XAUUSD BTC/USD ETH/USD)'
    )
    
    parser.add_argument(
        '--timeframe',
        default=TIMEFRAME,
        help=f'Candle timeframe (default: {TIMEFRAME})'
    )
    
    parser.add_argument(
        '--lookback',
        type=int,
        default=LOOKBACK_CANDLES,
        help=f'Number of candles (default: {LOOKBACK_CANDLES})'
    )
    
    parser.add_argument(
        '--capital',
        type=float,
        default=INITIAL_CAPITAL,
        help=f'Initial capital (default: {INITIAL_CAPITAL})'
    )
    
    parser.add_argument(
        '--no-cache',
        action='store_true',
        help='Do not use cached data'
    )
    
    parser.add_argument(
        '--clear-cache',
        action='store_true',
        help='Clear cache before running'
    )
    
    args = parser.parse_args()
    
    # Run backtest
    run_backtest(
        symbols=args.symbols,
        timeframe=args.timeframe,
        lookback=args.lookback,
        capital=args.capital,
        use_cache=not args.no_cache,
        clear_cache=args.clear_cache
    )


if __name__ == "__main__":
    main()
