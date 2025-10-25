import numpy as np
import pandas as pd
from statsmodels.tsa.ar_model import AutoRegResults
from scipy.stats import norm
import warnings 
from statsmodels.tools.sm_exceptions import ValueWarning
warnings.simplefilter('ignore',ValueWarning)
warnings.simplefilter(action='ignore',category=FutureWarning)
class ARModel:
    def __init__(self,fitted_model:AutoRegResults):
        self.params = fitted_model.params
        # Derive AR order robustly across statsmodels versions
        if hasattr(fitted_model, 'ar_lags') and fitted_model.ar_lags is not None:
            self.p_order = len(fitted_model.ar_lags)
        elif hasattr(fitted_model, 'params'):
            # params = [const, phi1..phi_p]
            self.p_order = max(len(self.params) - 1, 1)
        elif hasattr(getattr(fitted_model, 'model', None), '_maxlag'):
            self.p_order = int(getattr(fitted_model.model, '_maxlag'))
        else:
            self.p_order = 1
        # Use positional indexing to avoid pandas Series label ambiguity
        self.phi_0 = self.params.iloc[0]
        self.ar_coeffs = self.params.iloc[1:]
        self.sigma2 = fitted_model.sigma2


        self.historical_mean=self.phi_0/(1-np.sum(self.ar_coeffs))

        #Now the model runs simulations to get convergence probability-done using Monte carlo simulationm(random sample many many times)
    def _simulate_cp(self,recent_spread:pd.Series,trading_days_left:int):
            #returns true if the spread converges to mean and returns false if not
        spread_path=list(recent_spread.values[-self.p_order:])#start at today and go back how many ever lag days 
        noise_std=np.sqrt(self.sigma2)

        for i in range(trading_days_left):
                #   AR FORMULA:
            predicted_val=self.phi_0+np.dot(self.ar_coeffs,spread_path[-self.p_order:][::-1])
            next_val=predicted_val+np.random.normal(0,noise_std)#because the actual value in real wordl will be different

            if(spread_path[-1]>self.historical_mean and next_val<self.historical_mean or spread_path[-1]<self.historical_mean and next_val>self.historical_mean):
                return True#meaning converged
                
            spread_path.append(next_val)
        return False    
        
    def check_entry_signal(self,recent_spread:pd.Series,trading_days_left:int,no_of_sims:int=50):
            #checks and returns whether we should buy or short
            #Note that in this Im using 0.5 as the probability to decide
        current_spread=recent_spread.iloc[-1]
        convergences=sum(self._simulate_cp(recent_spread,trading_days_left)for i in range(no_of_sims))
        cp=convergences/no_of_sims#cp-> convergence prob
            
            #threshold 0.5 so 
        if cp<0.5:#less than 50% chance of spread returning to historical mean 
            return None
            

            #GROWTH THRESHOLD(MAXIMIZING PROFIT)
            #To maximize our profit,we should try to trade at the maximum distance from the mean possible at all before it starts reconvering to bhgistorical mean
        predicted_next_spread = self.phi_0 + np.dot(self.ar_coeffs, recent_spread.values[-self.p_order:][::-1])
        noise_std=np.sqrt(self.sigma2)
                    # We want to calculate P(|S_t+1-mu|>|S_t-mu|) < tau,-.so we only trade if waiting mroe will decrease our gains,Tau is taken as 0.2 in the paper
        distance_from_mean=abs(current_spread-self.historical_mean)
            #probability of being outside range ([mu-dist,mu+dist])
        prob_further = norm.cdf(self.historical_mean - distance_from_mean, loc=predicted_next_spread, scale=noise_std) + (1-norm.cdf(self.historical_mean + distance_from_mean, loc=predicted_next_spread, scale=noise_std))

        if prob_further>=0.2:#(TAU)# prob further is the prob that spread will move even further away from mean in next step(bad)
            return None
            
        if current_spread<self.historical_mean:
            return 'BUY'#A<B    SO Buy stock A and short B since we are predicting that it goes up towards mean
        else:
            return 'SHORT'#B<A so Short A and Buy B since we are predicting that it goes downwards tow. mean
            


class AMModel(ARModel):#Be4cause Adjusted mean inherits most of itrs properties from AR
    def __init__(self, fitted_model: AutoRegResults, window_size_q: int = 5):
        super().__init__(fitted_model)
        self.q = window_size_q
        self.trading_paused = False
        self.current_mean = self.historical_mean # Start with the historical mean

        # Calculate the predicted process variance for comparison
        #This is used to detect a shift in the mean 
        self.predicted_variance = self.sigma2 / (1 - np.sum(self.ar_coeffs))**2 if (1 - np.sum(self.ar_coeffs)) != 0 else self.sigma2

    def update_mean_and_state(self, recent_spread: pd.Series):
        if(len(recent_spread)<self.q):
            return  #Not enough data to calculate moving average
        moving_window=recent_spread.iloc[-self.q:]
        mu_t=np.mean(moving_window)
        sigma2_mu_t = np.var(moving_window)
        
        if abs(sigma2_mu_t-self.predicted_variance)>self.predicted_variance:
            self.trading_paused=True#(Unstable variance)
            #  So stop trading if the models prdicted variance is very different from what we observe
        else:
            self.trading_paused=False
            self.current_mean=mu_t#mean of the current window
            self.phi_0=self.current_mean*(1-np.sum(self.ar_coeffs))
    def check_entry_signal(self, recent_spread: pd.Series, trading_days_left: int, no_of_sims: int = 50):
        self.update_mean_and_state(recent_spread)#use the latest data

        if self.trading_paused:
            return None
        current_spread=recent_spread.iloc[-1]
        convergences=sum(self._simulate_cp(recent_spread,trading_days_left)for i in range(no_of_sims))
        cp=convergences/no_of_sims#cp-> convergence prob
        
        #threshold 0.5 so 
        if cp<0.5:#less than 50% chance of spread returning to historical mean 
            return None
        

        #GROWTH THRESHOLD(MAXIMIZING PROFIT)
        #To maximize our profit,we should try to trade at the maximum distance from the mean possible at all before it starts reconvering to bhgistorical mean
        predicted_next_spread = self.phi_0 + np.dot(self.ar_coeffs, recent_spread.values[-self.p_order:][::-1])
        noise_std=np.sqrt(self.sigma2)
                # We want to calculate P(|S_t+1-mu|>|S_t-mu|) < tau,-.so we only trade if waiting mroe will decrease our gains,Tau is taken as 0.2 in the paper
        distance_from_mean=abs(current_spread-self.current_mean)
        #probability of being outside range ([mu-dist,mu+dist])
        prob_further = norm.cdf(self.current_mean - distance_from_mean, loc=predicted_next_spread, scale=noise_std) + (1-norm.cdf(self.current_mean + distance_from_mean, loc=predicted_next_spread, scale=noise_std))

        if prob_further>=0.2:#(TAU)# prob further is the prob that spread will move even further away from mean in next step(bad)
            return None
        
        if current_spread<self.current_mean:
            return 'BUY'#A<B    SO Buy stock A and short B since we are predicting that it goes up towards mean
        else:
            return 'SHORT'#B<A so Short A and Buy B since we are predicting that it goes downwards tow. mean
            
            