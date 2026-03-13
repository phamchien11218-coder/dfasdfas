"""
Dashboard module - Real-time monitoring and reporting with charts.
"""
import json
import os
from datetime import datetime, timedelta
from typing import Dict, List, Optional
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.express as px
from plotly.offline import plot

from config import SYMBOLS, PLOT_DIR
from data_loader import DataLoader
from strategy import FibonacciStrategy, TradeSignal
from ai_sl import AIStopLoss


class TradingDashboard:
    """
    Dashboard for monitoring trading bot performance,
    displaying metrics, and generating reports with charts.
    """
    
    def __init__(self, output_dir: str = "dashboard"):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        os.makedirs(f"{output_dir}/charts", exist_ok=True)
        os.makedirs(f"{output_dir}/reports", exist_ok=True)
        
        self.strategy = FibonacciStrategy()
        self.ai_sl = AIStopLoss()
        self.current_data = {}
        self.signals_history = []
        self.metrics = {}
    
    def fetch_current_data(self, symbols: List[str] = None) -> Dict[str, pd.DataFrame]:
        """Fetch current data for all symbols."""
        if symbols is None:
            symbols = SYMBOLS
        
        loader = DataLoader()
        for symbol in symbols:
            try:
                df = loader.fetch_ohlcv(symbol, limit=100)
                self.current_data[symbol] = df
                print(f"Loaded {symbol}: {len(df)} candles")
            except Exception as e:
                print(f"Error loading {symbol}: {e}")
        
        return self.current_data
    
    def generate_signals_report(self, symbol: str) -> Dict:
        """
        Generate detailed signals report for a symbol.
        
        Returns:
            Dict with signal analysis and metrics
        """
        if symbol not in self.current_data:
            return {"error": f"No data for {symbol}"}
        
        df = self.current_data[symbol]
        
        # Generate signals
        signals = self.strategy.generate_signals(
            df,
            stop_loss_func=self.ai_sl.calculate_stop_loss,
            check_premium_discount=True
        )
        
        # Calculate metrics
        report = {
            "symbol": symbol,
            "timestamp": datetime.now().isoformat(),
            "data_points": len(df),
            "total_signals": len(signals),
            "current_price": df['close'].iloc[-1],
            "signals": []
        }
        
        for sig in signals[-10:]:  # Last 10 signals
            signal_info = {
                "time": str(sig.timestamp),
                "entry": sig.entry_price,
                "stop_loss": sig.stop_loss,
                "take_profit": sig.take_profit,
                "risk_reward": round(sig.risk_reward(), 2),
                "swing_high": sig.swing_high,
                "swing_low": sig.swing_low,
                "fib_0": sig.fib_levels['fib_0'],
                "fib_0236": sig.fib_levels['fib_0.236'],
                "fib_0382": sig.fib_levels['fib_0.382'],
                "potential_profit": round(sig.take_profit - sig.entry_price, 2),
                "potential_loss": round(sig.entry_price - sig.stop_loss, 2)
            }
            report["signals"].append(signal_info)
        
        return report
    
    def create_price_chart(self, symbol: str, df: pd.DataFrame, signals: List[TradeSignal]) -> go.Figure:
        """
        Create interactive price chart with signals and Fibonacci levels.
        
        Returns:
            Plotly Figure object
        """
        fig = make_subplots(
            rows=2, cols=1,
            shared_xaxes=True,
            vertical_spacing=0.03,
            row_heights=[0.7, 0.3],
            subplot_titles=(f'{symbol} Price & Signals', 'Volume')
        )
        
        # Candlestick chart
        fig.add_trace(
            go.Candlestick(
                x=df.index,
                open=df['open'],
                high=df['high'],
                low=df['low'],
                close=df['close'],
                name='Price'
            ),
            row=1, col=1
        )
        
        # VWAP line
        df_with_indicators = self.strategy.add_indicators(df)
        if 'vwap' in df_with_indicators.columns:
            fig.add_trace(
                go.Scatter(
                    x=df.index,
                    y=df_with_indicators['vwap'],
                    name='VWAP',
                    line=dict(color='purple', width=1, dash='dot')
                ),
                row=1, col=1
            )
        
        # Plot signals
        for sig in signals:
            # Entry point
            fig.add_trace(
                go.Scatter(
                    x=[sig.timestamp],
                    y=[sig.entry_price],
                    mode='markers',
                    marker=dict(
                        symbol='triangle-up',
                        size=15,
                        color='green'
                    ),
                    name=f'Entry {sig.entry_price:.2f}',
                    showlegend=False
                ),
                row=1, col=1
            )
            
            # SL line
            fig.add_trace(
                go.Scatter(
                    x=[sig.timestamp, sig.timestamp + timedelta(hours=2)],
                    y=[sig.stop_loss, sig.stop_loss],
                    mode='lines',
                    line=dict(color='red', width=1, dash='dash'),
                    name=f'SL {sig.stop_loss:.2f}',
                    showlegend=False
                ),
                row=1, col=1
            )
            
            # TP line
            fig.add_trace(
                go.Scatter(
                    x=[sig.timestamp, sig.timestamp + timedelta(hours=2)],
                    y=[sig.take_profit, sig.take_profit],
                    mode='lines',
                    line=dict(color='green', width=1, dash='dash'),
                    name=f'TP {sig.take_profit:.2f}',
                    showlegend=False
                ),
                row=1, col=1
            )
            
            # Fibonacci levels
            colors = ['gray', 'blue', 'orange', 'yellow', 'red', 'gray']
            fib_names = ['fib_0', 'fib_0.236', 'fib_0.382', 'fib_0.5', 'fib_0.618', 'fib_1']
            
            for i, fib_name in enumerate(fib_names):
                if fib_name in sig.fib_levels:
                    fig.add_hline(
                        y=sig.fib_levels[fib_name],
                        line=dict(color=colors[i], width=0.5, dash='dot'),
                        annotation_text=f"{fib_name}",
                        annotation_position="right",
                        row=1, col=1
                    )
        
        # Volume bars
        if 'volume' in df.columns:
            fig.add_trace(
                go.Bar(
                    x=df.index,
                    y=df['volume'],
                    name='Volume',
                    marker_color='blue'
                ),
                row=2, col=1
            )
        
        # Layout
        fig.update_layout(
            title=f'{symbol} - Fibonacci Rejection Strategy Dashboard',
            xaxis_rangeslider_visible=False,
            height=800,
            template='plotly_dark',
            showlegend=True,
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=1.02,
                xanchor="right",
                x=1
            )
        )
        
        fig.update_yaxes(title_text="Price", row=1, col=1)
        fig.update_yaxes(title_text="Volume", row=2, col=1)
        
        return fig
    
    def create_metrics_dashboard(self, backtest_results: Dict) -> go.Figure:
        """
        Create metrics dashboard from backtest results.
        
        Returns:
            Plotly Figure with metrics charts
        """
        # Extract data
        symbols = []
        winrates = []
        profits = []
        drawdowns = []
        trades = []
        
        for symbol, result in backtest_results.items():
            if symbol == 'PORTFOLIO' or 'error' in result:
                continue
            symbols.append(symbol)
            winrates.append(result.get('win_rate', 0) * 100)
            profits.append(result.get('total_profit', 0))
            drawdowns.append(result.get('max_drawdown', 0))
            trades.append(result.get('num_trades', 0))
        
        # Create subplots
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=(
                'Win Rate by Symbol (%)',
                'Total Profit by Symbol ($)',
                'Max Drawdown by Symbol (%)',
                'Number of Trades'
            ),
            specs=[
                [{"type": "bar"}, {"type": "bar"}],
                [{"type": "bar"}, {"type": "bar"}]
            ]
        )
        
        # Win rate
        fig.add_trace(
            go.Bar(
                x=symbols,
                y=winrates,
                name='Win Rate',
                marker_color='green'
            ),
            row=1, col=1
        )
        
        # Profit
        colors = ['green' if p > 0 else 'red' for p in profits]
        fig.add_trace(
            go.Bar(
                x=symbols,
                y=profits,
                name='Profit',
                marker_color=colors
            ),
            row=1, col=2
        )
        
        # Drawdown
        fig.add_trace(
            go.Bar(
                x=symbols,
                y=drawdowns,
                name='Drawdown',
                marker_color='orange'
            ),
            row=2, col=1
        )
        
        # Trades
        fig.add_trace(
            go.Bar(
                x=symbols,
                y=trades,
                name='Trades',
                marker_color='blue'
            ),
            row=2, col=2
        )
        
        fig.update_layout(
            title='Trading Performance Dashboard',
            height=600,
            template='plotly_dark',
            showlegend=False
        )
        
        return fig
    
    def generate_full_report(self) -> str:
        """
        Generate full HTML report with all charts and metrics.
        
        Returns:
            Path to generated HTML report
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        report_path = f"{self.output_dir}/reports/report_{timestamp}.html"
        
        # Fetch data
        self.fetch_current_data()
        
        # Generate reports for each symbol
        all_signals = []
        html_parts = [
            "<html><head><title>Fibonacci Trading Bot Dashboard</title></head>",
            "<body style='background-color: #1a1a1a; color: white; font-family: Arial;'>",
            f"<h1 style='text-align: center;'>Fibonacci Trading Bot Dashboard</h1>",
            f"<p style='text-align: center;'>Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>",
            "<hr>"
        ]
        
        for symbol in self.current_data.keys():
            df = self.current_data[symbol]
            
            # Generate signals
            signals = self.strategy.generate_signals(
                df,
                stop_loss_func=self.ai_sl.calculate_stop_loss,
                check_premium_discount=True
            )
            
            all_signals.extend(signals)
            
            # Signal report
            report = self.generate_signals_report(symbol)
            
            html_parts.append(f"<h2>{symbol} Analysis</h2>")
            html_parts.append(f"<p>Current Price: ${report['current_price']:.2f}</p>")
            html_parts.append(f"<p>Total Signals: {report['total_signals']}</p>")
            
            # Create and save chart
            fig = self.create_price_chart(symbol, df, signals)
            chart_path = f"{self.output_dir}/charts/{symbol.replace('/', '_')}_{timestamp}.html"
            plot(fig, filename=chart_path, auto_open=False)
            
            # Embed chart
            html_parts.append(f'<iframe src="charts/{symbol.replace("/", "_")}_{timestamp}.html" width="100%" height="600px"></iframe>')
            
            # Signal table
            if report['signals']:
                html_parts.append("<h3>Recent Signals</h3>")
                html_parts.append("<table border='1' style='border-collapse: collapse; width: 100%;'>")
                html_parts.append("<tr style='background-color: #333;'><th>Time</th><th>Entry</th><th>SL</th><th>TP</th><th>R:R</th><th>P/L</th></tr>")
                
                for sig in report['signals']:
                    pl_color = 'lightgreen' if sig['potential_profit'] > 0 else 'lightcoral'
                    html_parts.append(f"""
                        <tr>
                            <td>{sig['time']}</td>
                            <td>${sig['entry']:.2f}</td>
                            <td style='color: red;'>${sig['stop_loss']:.2f}</td>
                            <td style='color: green;'>${sig['take_profit']:.2f}</td>
                            <td>{sig['risk_reward']:.2f}</td>
                            <td style='color: {pl_color};'>
                                +${sig['potential_profit']:.2f} / -${sig['potential_loss']:.2f}
                            </td>
                        </tr>
                    """)
                
                html_parts.append("</table>")
            
            html_parts.append("<hr>")
        
        # Summary metrics
        html_parts.append("<h2>Portfolio Summary</h2>")
        html_parts.append(f"<p>Total Signals Across All Symbols: {len(all_signals)}</p>")
        
        if all_signals:
            avg_rr = np.mean([s.risk_reward() for s in all_signals])
            html_parts.append(f"<p>Average Risk:Reward Ratio: {avg_rr:.2f}</p>")
        
        html_parts.append("</body></html>")
        
        # Write report
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(html_parts))
        
        print(f"Dashboard report saved: {report_path}")
        return report_path
    
    def run_live_monitor(self, interval_minutes: int = 5):
        """
        Run live monitoring dashboard (for continuous updates).
        
        Args:
            interval_minutes: Update interval in minutes
        """
        print(f"Starting live dashboard (update every {interval_minutes} minutes)...")
        print("Press Ctrl+C to stop")
        
        try:
            while True:
                print(f"\n[{datetime.now().strftime('%H:%M:%S')}] Updating dashboard...")
                
                report_path = self.generate_full_report()
                print(f"Dashboard updated: {report_path}")
                
                # Wait for next update
                import time
                time.sleep(interval_minutes * 60)
                
        except KeyboardInterrupt:
            print("\nDashboard stopped.")


if __name__ == "__main__":
    # Generate dashboard report
    dashboard = TradingDashboard()
    
    print("="*60)
    print("GENERATING TRADING DASHBOARD")
    print("="*60)
    
    report_path = dashboard.generate_full_report()
    
    print(f"\nOpen this file in browser to view dashboard:")
    print(f"file://{os.path.abspath(report_path)}")
