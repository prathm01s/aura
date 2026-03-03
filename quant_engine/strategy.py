import numpy as np
import pandas as pd
import statsmodels.api as sm
from hmmlearn.hmm import GaussianHMM
from scipy.optimize import minimize_scalar
from scipy.integrate import quad
import warnings
import logging
import json

warnings.filterwarnings("ignore")
logging.getLogger("hmmlearn").setLevel(logging.ERROR)

class FastOUOptimizer:
    """
    Optimizes the entry threshold for an Ornstein-Uhlenbeck process to maximize the expected profit rate.
    Uses numerical integration to calculate the Mean First Passage Time (MFPT).
    """
    def __init__(self, theta, mu, sigma, cost):
        """
        Args:
            theta (float): Mean reversion speed.
            mu (float): Long-term mean level.
            sigma (float): Volatility of the process.
            cost (float): Transaction cost in the same units as the spread (bps * price).
        """
        self.theta = float(theta)
        self.mu = float(mu)
        self.sigma = float(sigma)
        self.cost = float(cost)

    def expected_cycle_time_series(self, d):
        """
        Calculates the expected time to go from mu -> mu+d -> mu (round trip).
        Approximated as 2 * First Passage Time from mu to mu+d.
        Formula involves integral of exp(u^2).
        """
        if self.theta <= 1e-6: return 1e6
        scale = np.sqrt(np.pi) / (self.sigma * np.sqrt(self.theta))
        def integrand(x):
            return np.exp((x**2 * self.theta) / self.sigma**2)
        try:
            val, _ = quad(integrand, 0, d, limit=50)
            return val * scale * 2.0
        except:
            return 1e6

    def solve(self):
        """
        Finds the optimal threshold 'd' that maximizes (d - cost) / ExpectedCycleTime.
        Returns:
            float: Optimal threshold d*.
        """
        def objective(d):
            profit = d - self.cost
            if profit <= 0: return 1e9
            if d < 0.05 * self.sigma: return 1e9
            time = self.expected_cycle_time_series(d)
            if time < 1e-3: return 1e9
            return -(profit / time)
        bnds = (0.5 * self.sigma, 5.0 * self.sigma)
        res = minimize_scalar(objective, bounds=bnds, method='bounded')
        return res.x if res.success else 1.0 * self.sigma

class RegimeAdaptiveStrategy:
    """
    Core trading strategy that adapts to market regimes using Hidden Markov Models (HMM).
    
    Logic:
    1.  Detects Regime (Calm vs Volatile) using HMM on spread changes.
    2.  If Calm: Models spread as Ornstein-Uhlenbeck (OU) process.
    3.  Calculates optimal entry/exit thresholds using Stochastic Control.
    4.  Generates signals (-1, 0, 1) based on current spread vs thresholds.
    """
    def __init__(self, config):
        """
        Args:
            config (dict): Configuration dictionary containing:
                - lookback (int): Rolling window size.
                - cost_bps (float): Transaction cost in bps.
                - min_prob_calm (float): Minimum HMM probability to trade.
                - max_phi (float): Max AR(1) coefficient (stability check).
                - data_interval (str): '1h', '1d', etc. for dt calculation.
        """
        self.config = config
        self.lookback = config['lookback']
        self.cost_bps = config['cost_bps']
        self.min_prob_calm = config['min_prob_calm']
        self.max_phi = config['max_phi']
        
        # Dynamic Time Physics
        interval = config.get('data_interval', '1h')
        if interval == '1h':
            self.dt = 1.0 / (252.0 * 6.5)
        elif interval == '1d':
            self.dt = 1.0 / 252.0
        elif interval == '1m':
            self.dt = 1.0 / (252.0 * 6.5 * 60)
        else:
            # Default fallback or manual override in config?
            # Using 1h default if unknown
            self.dt = 1.0 / (252.0 * 6.5)
        
        # State
        self.beta = 1.0
        self.alpha = 0.0
        self.threshold = None
        self.prob_calm = 0.5
        self.mu_ou = 0.0
        self.position = 0
        
    def recalibrate(self, history_y, history_x):
        """
        Recalibrates the model using historical data.
        Updates self.beta, self.alpha, self.threshold, self.prob_calm, self.mu_ou.
        Expects history_y and history_x to be pandas Series of log prices.
        """
        if len(history_y) < self.lookback:
            return

        # 1. Rolling OLS
        Y = history_y.iloc[-self.lookback:]
        X = history_x.iloc[-self.lookback:]
        
        A = np.vstack([X, np.ones(len(X))]).T
        try:
            m, c = np.linalg.lstsq(A, Y, rcond=None)[0]
            self.beta = m
            self.alpha = c
        except:
            self.beta = 1.0
            self.alpha = 0.0
            
        # 2. HMM
        spread_hist = Y - (self.beta * X + self.alpha)
        X_hmm = spread_hist.diff().dropna().values.reshape(-1, 1)
        
        if len(X_hmm) > 10:
            try:
                # Fix: Increase n_iter for convergence
                hmm = GaussianHMM(n_components=2, covariance_type="full", n_iter=100, random_state=42)
                hmm.fit(X_hmm)
                last_feat = X_hmm[-1].reshape(1, -1)
                probs = hmm.predict_proba(last_feat)[0]
                covars = [hmm.covars_[i][0][0] for i in range(hmm.n_components)]
                calm_idx = np.argmin(covars)
                self.prob_calm = probs[calm_idx]
            except:
                self.prob_calm = 0.5
        else:
            self.prob_calm = 0.5
            
        # 3. OU Optimization
        self.threshold = None
        
        if self.prob_calm > self.min_prob_calm:
            X_ou = spread_hist.values
            lag1 = X_ou[:-1]
            curr = X_ou[1:]
            A_ou = np.vstack([lag1, np.ones(len(lag1))]).T
            try:
                phi, const = np.linalg.lstsq(A_ou, curr, rcond=None)[0]
                
                # Fix: Domain error check (phi > 0)
                if 0.001 < phi < self.max_phi:
                    # Fix: Use dynamic dt
                    dt = self.dt
                    theta = -np.log(phi) / dt
                    resid = curr - (phi * lag1 + const)
                    var_e = np.var(resid)
                    sigma_ou = np.sqrt(var_e * 2 * theta / (1 - phi**2))
                    self.mu_ou = const / (1 - phi)
                    
                    opt = FastOUOptimizer(theta, self.mu_ou, sigma_ou, self.cost_bps)
                    self.threshold = opt.solve()
                else:
                    self.threshold = None
            except:
                self.threshold = None

    def get_signal(self, price_y, price_x):
        """
        Determines the trading signal based on current prices and calibrated parameters.
        Returns: new_position (-1, 0, 1)
        """
        log_y = np.log(price_y)
        log_x = np.log(price_x)
        
        curr_spread = log_y - (self.beta * log_x + self.alpha)
        
        new_position = self.position
        
        if self.prob_calm < self.min_prob_calm or self.threshold is None:
            return 0
        
        # Entry
        if self.position == 0:
            if curr_spread < self.mu_ou - self.threshold:
                new_position = 1
            elif curr_spread > self.mu_ou + self.threshold:
                new_position = -1
        # Exit
        elif self.position == 1:
            if curr_spread >= self.mu_ou:
                new_position = 0
            elif curr_spread < self.mu_ou - 3.0 * self.threshold:
                new_position = 0
        elif self.position == -1:
            if curr_spread <= self.mu_ou:
                new_position = 0
            elif curr_spread > self.mu_ou + 3.0 * self.threshold:
                new_position = 0
                
        return new_position

    def set_position(self, p):
        self.position = p
    
    def get_state(self):
        # Fix: Cast to native types for JSON serialization
        return {
            'beta': float(self.beta),
            'alpha': float(self.alpha),
            'threshold': float(self.threshold) if self.threshold is not None else None,
            'prob_calm': float(self.prob_calm),
            'mu_ou': float(self.mu_ou),
            'position': int(self.position)
        }

    def set_state(self, state):
        self.beta = state.get('beta', 1.0)
        self.alpha = state.get('alpha', 0.0)
        self.threshold = state.get('threshold', None)
        self.prob_calm = state.get('prob_calm', 0.5)
        self.mu_ou = state.get('mu_ou', 0.0)
        self.position = state.get('position', 0)
