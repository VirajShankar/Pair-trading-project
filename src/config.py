#   stores all the actual parameters we use for our model


START_DATE = "2019-01-01"
END_DATE = "2025-01-01"

# A sample list of S&P 500 tickers from different sectors
# For a full run, you would replace this with a complete list of S&P 500 stocks
TICKERS = [
    'AAPL', 'MSFT', 'AMZN', 'GOOGL',  
    'JPM', 'BAC', 'WFC', 'C',         
    'XOM', 'CVX', 'SLB', 'COP',        
    'JNJ', 'PFE', 'UNH', 'MRK'         
]

 
STRATEGY = 'AM'#We finally use AM model
#Parameters
P_ORDER = 2     #p
Q_WINDOW = 5    #q
TOP_N_PAIRS = 20  


FORMATION_PERIOD = 125
TRADING_PERIOD = 60