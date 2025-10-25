import numpy as np
import pandas as pd
from statsmodels.tsa.ar_model import AutoReg

from itertools import combinations



#Defines baseline(sum of squared diff and Vanilla AR models)
def find_ssd_pairs(normalized_prices_df:pd.DataFrame):
    ticks=normalized_prices_df.columns
    pair_score=[]

    ticker_pairs=(list(combinations(ticks,2)))
    print("Calculating sum of squared distance for all possible ticker pair combinations->")
    for stock1,stock2 in ticker_pairs:
            ssd=np.sum((normalized_prices_df[stock1]-normalized_prices_df[stock2])**2)
            pair_score.append({#store as key value pairs
                'Stock 1':stock1,
                'Stock 2':stock2,
                'SSD':ssd
            })
    #now create a df for the new ssd,sort by rank and reset indices back to 0 based
    ssd_df=pd.DataFrame(pair_score).sort_values(by='SSD',ascending=True).reset_index(drop=True)
    return ssd_df



#Now,Autoregressive model

def find_ar_pairs(normalized_prices_df:pd.DataFrame,p_order:int=1):
    ticks=normalized_prices_df.columns
    pair_score=[]
    ticker_pairs=(list(combinations(ticks,2)))
    print("Fitting AR for all ticker pairs")
    for stock1,stock2 in ticker_pairs:
        spread=normalized_prices_df[stock1]-normalized_prices_df[stock2]
        try:
             model=AutoReg(spread,lags=p_order,trend='c').fit()#We use only the previous data to predict,and we dont use any trend 
             ar_coeffs=model.params[1:]#Remove the first parameter,and keep the rest(keep only the learned AR coeffs and not the first constant term(keep phi1 to phi(p))
             l2_norm=np.linalg.norm(ar_coeffs)#Does root(phi1^2+phi2^2....)
             pair_score.append({
                        'Stock 1':stock1,
                        'Stock 2':stock2,
                        'L2_norm':l2_norm
                        
                  })
        except Exception as e:
             print(f"Sorry there was an error when fitting the AR model for the pair ({stock1}, {stock2}) ,Error:{e}")
             continue
        
    ar_df=pd.DataFrame(pair_score).sort_values(by='L2_norm',ascending=True).reset_index(drop=True)
    return ar_df

    