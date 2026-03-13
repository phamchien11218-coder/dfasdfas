"""
Backtest module - Integrates strategy with backtesting.py engine.
"""
import json
import os
from typing import Dict, List, Optional
from datetime import datetime
import pandas as pd
import numpy as np
from backtesting import Backtest, Strategy
from backtesting.lib import crossover

from config import (
    INITIAL_CAPITAL,
    RISK_PER_TRADE,
    COMMISSION,
    SLIPPAGE,
    SAVE_PLOTS,
    PLOT_DIR
)
from strategy import FibonacciStrategy, TradeSignal
from ai_sl import AIStopLoss


class FibonacciBacktestStrategy(Strategy):
    """
    Backtesting.py Strategy implementation for Fibonacci rejection strategy.
    """
    
    # Strategy parameters
    risk_per_trade = RISK_PER_TRADE
    
    def init(self):
        """Initialize strategy - called once at start."""
        self.strategy = FibonacciStrategy()
        self.ai_sl = AIStopLoss()
        self.signals = []
        self.current_signal_idx = 0
        
        # Generate all signals upfront
        df = pd.DataFrame({
            'open': self.data.Open,
            'high': self.data.High,
            'low': self.data.Low,
            'close': self.data.Close,
            'volume': self.data.Volume
        }, index=self.data.index)
        
        all_signals = self.strategy.generate_signals(
            df,
            stop_loss_func=self._get_stop_loss
        )
        
        # Filter out invalid signals (SL must be < Entry for BUY)
        self.signals = []
        invalid_count = 0
        for sig in all_signals:
            if sig.stop_loss >= sig.entry_price:
                invalid_count += 1
                continue
            if sig.take_profit <= sig.entry_price:
                invalid_count += 1
                continue
            self.signals.append(sig)
        
        if invalid_count > 0:
            print(f"Filtered out {invalid_count} invalid signals (SL >= Entry or TP <= Entry)")
        
        print(f"Strategy initialized with {len(self.signals)} valid signals")
    
    def _get_stop_loss(self, candles_df, entry_price, fib_levels, take_profit=None, direction="BUY"):
        """Wrapper to get AI stop loss with position sizing."""
        return self.ai_sl.calculate_stop_loss(
            candles_df, 
            entry_price, 
            fib_levels,
            take_profit=take_profit,
            direction=direction
        )
    
    def next(self):
        """Called on each new candle."""
        current_time = self.data.index[-1]
        
        # Check if we have a signal at this time
        if self.current_signal_idx < len(self.signals):
            signal = self.signals[self.current_signal_idx]
            
            # Check if it's time to enter
            if current_time >= signal.timestamp:
                if not self.position:  # Only enter if not already in position
                    self._enter_position(signal)
                self.current_signal_idx += 1
        
        # Check exit conditions if in position
        if self.position:
            self._check_exit()
    
    def _enter_position(self, signal: TradeSignal):
        """Enter a long position with validation."""
        # Validate order: SL < Entry < TP for BUY
        if signal.stop_loss >= signal.entry_price:
            print(f"\nSkipping signal at {signal.timestamp}: SL {signal.stop_loss:.2f} >= Entry {signal.entry_price:.2f}")
            return
        
        if signal.take_profit <= signal.entry_price:
            print(f"\nSkipping signal at {signal.timestamp}: TP {signal.take_profit:.2f} <= Entry {signal.entry_price:.2f}")
            return
        
        # Calculate position size based on AI recommendation
        position_size_pct = signal.position_size  # This now contains AI position_size_pct
        position_capital = self.equity * (position_size_pct / 100)
        position_size = position_capital / signal.entry_price
        
        # Ensure minimum position size for fractional trading
        if position_size < 0.0001:
            print(f"\nPosition size too small: {position_size:.8f}, using minimum")
            position_size = 0.0001
        
        print(f"\nPosition calc: AI_Size={position_size_pct}%, Capital=${position_capital:.2f}, Units={position_size:.6f}")
        
        # Enter long with fractional size
        self.buy(
            size=position_size,
            sl=signal.stop_loss,
            tp=signal.take_profit
        )
        
        print(f"\nEntered at {signal.timestamp}")
        print(f"  Entry: {signal.entry_price:.2f}")
        print(f"  SL: {signal.stop_loss:.2f}")
        print(f"  TP: {signal.take_profit:.2f}")
        print(f"  Size: {position_size:.8f}")
    
    def _check_exit(self):
        """Check if position should be exited."""
        # SL and TP are handled automatically by backtesting.py
        # This method can be extended for custom exit logic
        pass


class BacktestEngine:
    """Manages backtests for multiple symbols and portfolio aggregation."""
    
    def __init__(self, initial_capital: float = INITIAL_CAPITAL):
        self.initial_capital = initial_capital
        self.results = {}
        os.makedirs(PLOT_DIR, exist_ok=True)
    
    def run_single_backtest(
        self,
        df: pd.DataFrame,
        symbol: str,
        save_plot: bool = True
    ) -> Dict:
        """
        Run backtest on single symbol.
        
        Args:
            df: OHLCV DataFrame
            symbol: Symbol name
            save_plot: Whether to save HTML plot
            
        Returns:
            Dict with backtest metrics
        """
        # Prepare data for backtesting.py
        bt_data = pd.DataFrame({
            'Open': df['open'],
            'High': df['high'],
            'Low': df['low'],
            'Close': df['close'],
            'Volume': df.get('volume', 0)
        }, index=df.index)
        
        # Run backtest
        bt = Backtest(
            bt_data,
            FibonacciBacktestStrategy,
            cash=self.initial_capital,
            commission=COMMISSION,
            margin=1.0,  # No margin for spot
            trade_on_close=False
        )
        
        stats = bt.run()
        
        # Extract metrics
        result = {
            'symbol': symbol,
            'start_date': str(df.index[0]),
            'end_date': str(df.index[-1]),
            'initial_capital': self.initial_capital,
            'final_equity': stats['Equity Final [$]'],
            'total_return': stats['Return [%]'],
            'total_profit': stats['Equity Final [$]'] - self.initial_capital,
            'max_drawdown': stats['Max. Drawdown [%]'],
            'num_trades': stats['# Trades'],
            'win_rate': stats['Win Rate [%]'] / 100 if stats['Win Rate [%]'] else 0,
            'avg_trade': stats['Avg. Trade [$]'],
            'profit_factor': stats.get('Profit Factor', 0),
            'sharpe_ratio': stats.get('Sharpe Ratio', 0),
            'expectancy': stats['Expectancy [$]'],
            'sqn': stats.get('SQN', 0)
        }
        
        self.results[symbol] = result
        
        # Save plot
        if save_plot and SAVE_PLOTS:
            plot_path = os.path.join(PLOT_DIR, f"{symbol.replace('/', '_')}_backtest.html")
            bt.plot(filename=plot_path, open_browser=False)
            print(f"Plot saved: {plot_path}")
        
        return result
    
    def run_portfolio_backtest(
        self,
        data_dict: Dict[str, pd.DataFrame],
        save_plots: bool = True
    ) -> Dict:
        """
        Run backtests for multiple symbols and aggregate results.
        
        Args:
            data_dict: Dict mapping symbol to DataFrame
            save_plots: Whether to save individual plots
            
        Returns:
            Dict with individual and portfolio results
        """
        all_results = {}
        
        # Run individual backtests
        for symbol, df in data_dict.items():
            if df is None or len(df) < 100:
                print(f"Skipping {symbol}: insufficient data")
                continue
            
            print(f"\n{'='*60}")
            print(f"Backtesting {symbol}")
            print(f"{'='*60}")
            
            try:
                result = self.run_single_backtest(df, symbol, save_plots)
                all_results[symbol] = result
            except Exception as e:
                print(f"Error backtesting {symbol}: {e}")
                all_results[symbol] = {'error': str(e)}
        
        # Calculate portfolio metrics
        portfolio = self._calculate_portfolio_metrics(all_results)
        all_results['PORTFOLIO'] = portfolio
        
        self.results = all_results
        return all_results
    
    def _calculate_portfolio_metrics(self, results: Dict) -> Dict:
        """Calculate aggregated portfolio metrics from individual results."""
        valid_results = {
            k: v for k, v in results.items()
            if 'error' not in v and 'total_profit' in v
        }
        
        if not valid_results:
            return {'error': 'No valid backtest results'}
        
        total_trades = sum(r['num_trades'] for r in valid_results.values())
        total_profit = sum(r['total_profit'] for r in valid_results.values())
        
        # Weighted win rate by number of trades
        weighted_wins = sum(
            r['win_rate'] * r['num_trades']
            for r in valid_results.values()
        )
        avg_winrate = weighted_wins / total_trades if total_trades > 0 else 0
        
        # Max drawdown (worst case across all)
        max_dd = max(r['max_drawdown'] for r in valid_results.values())
        
        # Average Sharpe and other metrics
        avg_sharpe = np.mean([r['sharpe_ratio'] for r in valid_results.values()])
        
        return {
            'symbols': list(valid_results.keys()),
            'total_trades': total_trades,
            'total_profit': total_profit,
            'total_return_pct': (total_profit / self.initial_capital) * 100,
            'win_rate': avg_winrate,
            'max_drawdown': max_dd,
            'avg_sharpe_ratio': avg_sharpe,
            'num_symbols': len(valid_results)
        }
    
    def print_results(self, results: Optional[Dict] = None):
        """Print formatted backtest results."""
        if results is None:
            results = self.results
        
        print("\n" + "="*80)
        print("BACKTEST RESULTS")
        print("="*80)
        
        # Individual results
        for symbol, result in results.items():
            if symbol == 'PORTFOLIO':
                continue
            
            if 'error' in result:
                print(f"\n{symbol}: ERROR - {result['error']}")
                continue
            
            print(f"\n{'─'*60}")
            print(f"Symbol: {symbol}")
            print(f"{'─'*60}")
            print(f"Period: {result['start_date']} to {result['end_date']}")
            print(f"Initial Capital: ${result['initial_capital']:,.2f}")
            print(f"Final Equity:    ${result['final_equity']:,.2f}")
            print(f"Total Profit:    ${result['total_profit']:,.2f}")
            print(f"Total Return:    {result['total_return']:.2f}%")
            print(f"Max Drawdown:    {result['max_drawdown']:.2f}%")
            print(f"Number of Trades: {result['num_trades']}")
            print(f"Win Rate:        {result['win_rate']*100:.1f}%")
            print(f"Profit Factor:   {result['profit_factor']:.2f}")
            print(f"Sharpe Ratio:    {result['sharpe_ratio']:.2f}")
            print(f"Expectancy:      ${result['expectancy']:.2f}")
        
        # Portfolio summary
        if 'PORTFOLIO' in results and 'error' not in results['PORTFOLIO']:
            port = results['PORTFOLIO']
            print(f"\n{'='*60}")
            print("PORTFOLIO SUMMARY")
            print(f"{'='*60}")
            print(f"Symbols Tested: {port['num_symbols']}")
            print(f"Total Trades:   {port['total_trades']}")
            print(f"Total Profit:   ${port['total_profit']:,.2f}")
            print(f"Total Return:   {port['total_return_pct']:.2f}%")
            print(f"Win Rate:       {port['win_rate']*100:.1f}%")
            print(f"Max Drawdown:   {port['max_drawdown']:.2f}%")
            print(f"Avg Sharpe:     {port['avg_sharpe_ratio']:.2f}")
        
        print("\n" + "="*80)
    
    def save_results(self, filepath: Optional[str] = None):
        """Save results to JSON file."""
        if filepath is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filepath = f"backtest_results_{timestamp}.json"
        
        with open(filepath, 'w') as f:
            json.dump(self.results, f, indent=2)
        
        print(f"Results saved to: {filepath}")


if __name__ == "__main__":
    # Test with sample data
    import numpy as np
    
    np.random.seed(42)
    dates = pd.date_range('2024-01-01', periods=500, freq='5min')
    
    # Create synthetic data with some trend
    price = 5000 + np.cumsum(np.random.randn(500) * 5)
    
    df = pd.DataFrame({
        'open': price,
        'close': price + np.random.randn(500) * 2,
    }, index=dates)
    
    df['high'] = df[['open', 'close']].max(axis=1) + np.abs(np.random.randn(500)) * 10
    df['low'] = df[['open', 'close']].min(axis=1) - np.abs(np.random.randn(500)) * 10
    df['volume'] = np.random.randint(1000, 10000, 500)
    
    engine = BacktestEngine(initial_capital=10000)
    result = engine.run_single_backtest(df, "TEST")
    engine.print_results({'TEST': result})
