import pandas as pd
import numpy as np
from tqdm import tqdm # A library to show progress bars for loops

# Import all the modules you have built
from src.pair_selector import find_ssd_pairs, find_ar_pairs
from src.models import ARModel, AMModel
from statsmodels.tsa.ar_model import AutoReg

def run_backtest(
    normalized_prices_df: pd.DataFrame,
    strategy: str = 'AM',
    p_order: int = 2,#spread of last 2 days used by both ar and am models
    q_window: int = 5,#variance/instability of the last 5 days-Used in AM only
    top_n_pairs: int = 20
) -> (pd.DataFrame, dict):
  
    # As per the paper, use disjoint 185-day periods
    formation_period = 125
    trading_period = 60
    period_length = formation_period + trading_period
    
    all_trades = []
    open_positions = {} # To track the state of trades for each pair

    # Loop through the entire dataset in rolling windows
    for i in tqdm(range(0, len(normalized_prices_df) - period_length, period_length), desc="Backtesting Periods"):
        
   
        formation_df = normalized_prices_df.iloc[i : i + formation_period]
        trading_df = normalized_prices_df.iloc[i + formation_period : i + period_length]

        if strategy == 'SSD':
            # Note: SSD doesn't fit a model, so it can't be used with AR/AM models directly
            # This backtester is primarily for the AR/AM strategies
            print("SSD strategy is for pair selection only, cannot run AR/AM models.")
            return pd.DataFrame(), {}
        else:
            top_pairs_df = find_ar_pairs(formation_df, p_order=p_order)
        
        if top_pairs_df.empty:
            continue
            
        # Make sure column names match what's in pair_selector.py
        column_names = top_pairs_df.columns.tolist()
        stock1_col = [col for col in column_names if 'stock' in col.lower() and '1' in col.lower()][0]
        stock2_col = [col for col in column_names if 'stock' in col.lower() and '2' in col.lower()][0]
        selected_pairs = [tuple(x) for x in top_pairs_df.head(top_n_pairs)[[stock1_col, stock2_col]].values]

        active_models = {}
        for pair in selected_pairs:
            stock1, stock2 = pair
            spread = formation_df[stock1] - formation_df[stock2]
            
            # Fit the AR model on the formation period spread
            fitted_model = AutoReg(spread, lags=p_order, trend='c').fit()
            
            # Instantiate the chosen trading model
            if strategy == 'AM':
                active_models[pair] = AMModel(fitted_model, window_size_q=q_window)
            else: # 'AR' strategy
                active_models[pair] = ARModel(fitted_model)#key -pair ,value-the 


        for day in trading_df.index:
            trading_days_left = (trading_df.index[-1] - day).days

            for pair, model in active_models.items():
                stock1, stock2 = pair
                
                # Get all spread data up to the current day
                recent_spread = normalized_prices_df.loc[:day, stock1] - normalized_prices_df.loc[:day, stock2]
                current_spread_val = recent_spread.iloc[-1]
                
                # Check for an exit signal if a position is open
                if pair in open_positions:
                    position = open_positions[pair]
                    trade_mean = position['mean']
                    
                    # Exit condition: Spread crosses the mean
                    if (position['direction'] == 'BUY' and current_spread_val >= trade_mean) or \
                       (position['direction'] == 'SHORT' and current_spread_val <= trade_mean):
                        
                        trade_profit = (current_spread_val - position['entry_spread']) if position['direction'] == 'BUY' else (position['entry_spread'] - current_spread_val)
                        
                        all_trades.append({
                            'pair': pair, 'entry_date': position['entry_date'], 'exit_date': day,
                            'direction': position['direction'], 'entry_spread': position['entry_spread'],
                            'exit_spread': current_spread_val, 'profit': trade_profit
                        })
                        del open_positions[pair] # Close the position
                
                # If no position is open check for an entry signal
                else:
                    signal = model.check_entry_signal(recent_spread, trading_days_left)
                    if signal in ['BUY', 'SHORT']:
                        open_positions[pair] = {
                            'entry_date': day,
                            'entry_spread': current_spread_val,
                            'direction': signal,
                            'mean': model.current_mean if isinstance(model, AMModel) else model.historical_mean
                        }
        
        # At end of the trading period, close any remaining open positions
        for pair, position in list(open_positions.items()):
            final_spread = trading_df.iloc[-1][pair[0]] - trading_df.iloc[-1][pair[1]]
            trade_profit = (final_spread - position['entry_spread']) if position['direction'] == 'BUY' else (position['entry_spread'] - final_spread)
            all_trades.append({
                'pair': pair, 'entry_date': position['entry_date'], 'exit_date': trading_df.index[-1],
                'direction': position['direction'], 'entry_spread': position['entry_spread'],
                'exit_spread': final_spread, 'profit': trade_profit
            })
        open_positions.clear()

#ROI CALC

    trades_df = pd.DataFrame(all_trades)#Converts the liust intro a dataframe
    if trades_df.empty:
        return pd.DataFrame(), {'ROI': 0, 'Total Profit': 0, 'Num Trades': 0}

    # Simplified ROI: Total profit / Number of trades -acc to paper
    total_profit = trades_df['profit'].sum()
    num_trades = len(trades_df)
    simple_roi = total_profit / num_trades if num_trades > 0 else 0

    summary = {
        'Average Profit per Trade': simple_roi,
        'Total Profit': total_profit,
        'Number of Trades': num_trades,
        'Win Rate': (trades_df['profit'] > 0).mean() if num_trades > 0 else 0
    }

    return trades_df, summary