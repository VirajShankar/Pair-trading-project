#So this file deals with obtaining thew data from the yfinance api and performng cleaning/EDA

import yfinance as yf
import pandas as pd

TICKERS = ['AAPL', 'MSFT', 'GOOG', 'AMZN', 'JPM', 'BAC', 'XOM', 'CVX']


def download_data(tickers,start_date,end_date):
    data=yf.download(tickers,start=start_date,end=end_date,auto_adjust=False)
    # yfinance returns a MultiIndex with price fields; fall back gracefully if structure changes
    if isinstance(data.columns, pd.MultiIndex) and 'Adj Close' in data.columns.get_level_values(0):
        price_df = data['Adj Close']
    else:
        price_df = data
    return price_df.dropna(axis=1)#adj close-closing price of stock after everything 
#   So delete the missing value fields under column adj close

#In the paper,the authors have stated explicitly that all the prices in the time series should start at 1(normalized)
def normalize_prices(prices_df):
    return prices_df.apply(lambda x:x/x.iloc[0])#divide by the first value of each stock 



