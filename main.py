# main.py

import pandas as pd
from src import config
from src.data_handler import download_data, normalize_prices
from src.backtester import run_backtest

def main():
    """
    The main function to run the entire pairs trading backtest.
    """
    print("--- Starting Pairs Trading Backtest ---")
    
    #  Load and Prepare Data
    print(f"Downloading data for {len(config.TICKERS)} tickers from {config.START_DATE} to {config.END_DATE}...")
    price_data = download_data(
        tickers=config.TICKERS,
        start_date=config.START_DATE,
        end_date=config.END_DATE
    )
    normalized_price_data = normalize_prices(price_data)
    print("Data download and normalization complete.")

    # Run the Backtest
    print(f"\nRunning backtest with strategy: '{config.STRATEGY}'")
    print(f"AR Order (p): {config.P_ORDER}, AM Window (q): {config.Q_WINDOW}")
    
    all_trades_df, summary = run_backtest(
        normalized_prices_df=normalized_price_data,
        strategy=config.STRATEGY,
        p_order=config.P_ORDER,
        q_window=config.Q_WINDOW,
        top_n_pairs=config.TOP_N_PAIRS
    )

    # Display Results
    print("\n--- Backtest Complete ---")
    if not all_trades_df.empty:
        print("\n** Performance Summary **")
        for key, value in summary.items():
            print(f"{key}: {value:.4f}")

        print("\n** Sample of Trades **")
        print(all_trades_df.head(10))
    else:
        print("No trades were executed during the backtest.")

if __name__ == "__main__":
    main()