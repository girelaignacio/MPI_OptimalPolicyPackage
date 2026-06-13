# This is the optimal policy package for poverty reduction.
import itertools
import pandas as pd
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt


class OptimalPolicy:
    def __init__(self, params = None, poverty_line: float = None, weights: np.ndarray = None, max_size: int = None):
        
        if params is None:
            params = self._example
        self.params = params 
        self.target_indicators = None
        self.poverty_line = poverty_line
        self.weights = weights
        #assert max_size > 0, "Max size must be a positive integer."
        #assert max_size <= len(self.params), "Max size must be less than or equal to the number of parameters."
        
        #self.max_size = max_size
        
    @property    
    def _example(self):
        coefs = dict()
        # Main effects matrix
        J0 = np.array([[0.0 , 1.8 , -0.6, 0.0 , 0.0],
                [1.8 , 0.0 , 0.4 , 0.0 , 0.0],
                [-0.6 , 0.4 , 0.0 , 0.0 , 0.0],
                [0.0 , 0.0 , 0.0 , 0.0 , 1.5],
                [0.0 , 0.0 , 0.0 , 1.5 , 0.0]])

        h0 = np.array([[-1.2, -1.5, -0.8, -1.0, -1.1]])

        Jy = np.array([[0.0, 0.5, -0.3, 0.0 ,0.0],
                [0.5, 0.0 , 0.2, 0.0 ,0.0],
                [-0.3, 0.2, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.4],
                [0.0, 0.0, 0.0, 0.4, 0.0]])

        hy = np.array([[1.1, 0.9, 1.3, 1.0, 0.8]])
        coefs['h0'] = h0
        coefs['J0'] = J0
        coefs['hy'] = hy
        coefs['Jy'] = Jy
        
        return coefs
        
    def _poverty_status(self, x: np.ndarray) -> np.ndarray:
        return np.where(x @ self.weights >= self.cutoff, 1, 0)
    
    def __M0(self, X: np.ndarray) -> np.ndarray:
        G0_k = np.where(np.sum(X * self.weights, axis=1, keepdims=True) >= self.cutoff, X, 0) * self.weights 
        return np.mean(np.sum(G0_k, axis=1))
    
    def __sigmoid(self, z):
        return 1/(1 + np.exp(-z))
    
    def intervention_effect(self, X: np.ndarray, target_indicators: list) -> dict:
        """Calculate the intervention effect of a given package of indicators

        Args:
            X (np.ndarray): Household deprivation profiles
            target_indicators (list): List of indicator indices to be intervened
        """
        n, p = X.shape
        
        # Intervened household deprivation profiles
        X_I = X.copy()
        X_I[:,target_indicators] = 0.0
        
        # Multidimensional poverty status pre- and post-intervention
        Y = self._poverty_status(X).reshape(-1,1)
        Y_I = self._poverty_status(X_I).reshape(-1,1)
        poor_mask = Y.reshape(-1,1)  # shape (n,1)
        
        # Calculate probabilities for baseline and counterfactual scenarios
        p_base = self._compute_probabilities(X, Y, target_indicators)
        p_cf   = self._compute_probabilities(X_I, Y_I, target_indicators)
        
        Delta = p_base - p_cf  # shape (n, p - |I|)
        #%baseline, counterfactual = self._baseline(X, Y, target_indicators), self._counterfactual(X_I, Y_I, target_indicators)
        #%Delta = baseline - counterfactual # shape: (n, p-|I|)
        
        Delta_poor = Delta * poor_mask
        n_poor = poor_mask.sum()
        rest_indicators = [i for i in range(p) 
                        if i not in target_indicators]
        
        # Household level impact
        Phi_h = np.sum(Delta, axis=1)
        #%Phi_bar = (1/Y.sum()) * Phi_h.sum() / (p - len(target_indicators))
        Phi_norm = (Phi_h.sum() / n_poor) / (p - len(target_indicators))
        
        # Indicator level impact: AME by non-targeted indicator
        #%target_weights = [self.weights[i] for i in range(p) if i in target_indicators]
        #%censored_headcount_ratios = np.mean(X[:,target_indicators] * Y * target_weights, axis=0)
        #%Delta_j = np.mean(Delta, axis=0)
        Delta_j = np.sum(Delta_poor, axis=0) / n_poor
        
        
        # Impact on overall poverty M0
        M0 = self.__M0(X)
        M0_I = self.__M0(X_I)
        Delta_M0 = M0 - M0_I
    
        
        return {
                'package'     : target_indicators,
                'size'        : len(target_indicators),
                'Phi_norm'    : Phi_norm,
                'delta_M0'    : Delta_M0,
                'Delta_j'     : dict(zip(rest_indicators, Delta_j)),
                'n_poor'      : int(n_poor),
                'n_exit'      : int((poor_mask.squeeze() * 
                                    (1 - Y_I)).sum())
            }
        
    def _compute_probabilities(self, x: np.ndarray, y: np.ndarray, 
                            target_indicators: list) -> np.ndarray:
        h0 = self.params['h0']
        J0 = self.params['J0']
        hy = self.params['hy']
        Jy = self.params['Jy']
        
        n, p = x.shape
        rest_indicators = [i for i in range(p) 
                        if i not in target_indicators]
        
        p_matrix = np.zeros((n, len(rest_indicators)))
        
        for idx, j in enumerate(rest_indicators):
            # Calculate the probability of X_j given the rest
            log_prob_j =    (h0[:,j] 
                            + x @ J0[j,:] 
                            + (y * hy[:,j]).squeeze() 
                            + (x*y) @ Jy[j,:]) 
            
            prob_j = self.__sigmoid(log_prob_j)
            
            p_matrix[:, idx] = prob_j.squeeze()
            
        return p_matrix
            
    def _baseline(self, x: np.ndarray, y: np.ndarray, target_indicators: list) -> np.ndarray:
        h0 = self.params['h0']
        J0 = self.params['J0']
        hy = self.params['hy']
        Jy = self.params['Jy']
        
        
        n, p = x.shape
        rest_indicators = [i for i in range(p) if i not in target_indicators]
        
        p_base = np.zeros((n, len(rest_indicators)))
        for j_indicator in rest_indicators:
            # Calculate the probability of X_j given the rest
            log_prob_j = h0[:,j_indicator] + x @ J0[j_indicator,:] + \
            (y * hy[:,j_indicator]).squeeze() + (x*y) @ Jy[j_indicator,:]
            
            prob_j = self.__sigmoid(log_prob_j)
            
            p_base[:, rest_indicators.index(j_indicator)] = prob_j.squeeze()
            
        return p_base
    
    def _counterfactual(self, x: np.ndarray, y: np.ndarray, target_indicators: list) -> np.ndarray:
        h0 = self.params['h0']
        J0 = self.params['J0']
        hy = self.params['hy']
        Jy = self.params['Jy']

        n, p = x.shape
        rest_indicators = [i for i in range(p) if i not in target_indicators]

        p_counterfactual = np.zeros((n, len(rest_indicators)))
        for j_indicator in rest_indicators:
            # Calculate the probability of X_j given the rest
            log_prob_j = h0[:,j_indicator] + x @ J0[j_indicator,:] + \
                (y * hy[:,j_indicator]).squeeze() + (y*x) @ Jy[j_indicator,:]

            prob_j = self.__sigmoid(log_prob_j)

            p_counterfactual[:, rest_indicators.index(j_indicator)] = prob_j.squeeze()

        return p_counterfactual
    
    def optimal_policy(self, X: np.ndarray, cutoff: int, weights: np.ndarray, max_size: int = None, policy_packages: list = None):
        
        n, p = X.shape
        
        self.cutoff = cutoff
        self.weights = weights
        
        if policy_packages is None:
            policy_packages = []
            for m in range(1, max_size+1):
                combs = [list(x) for x in itertools.combinations(range(p), m)]
                policy_packages.extend([list(c) for c in combs])
    
        records = []
        for package in tqdm(policy_packages):
            result = self.intervention_effect(X, package)
            records.append({
                'package'  : str(package),
                'size'     : result['size'],
                'Phi_norm' : result['Phi_norm'],
                'delta_M0' : result['delta_M0'],
                'n_exit'   : result['n_exit']
            })
        
        self.policy_results = records
        
        return records
    
    def efficiency_frontier(self, policy_results: list = None):
        if policy_results is None:
            policy_results = self.policy_results
        
        df = pd.DataFrame(policy_results)
        # Pareto frontier 
        df['dominated'] = False

        for i, row in df.iterrows():
            # 'dominated' if there exists another package of the same size with higher Phi_norm and higher delta_M0
            # con mayor Phi_norm Y mayor delta_M0
            same_size = df[df['size'] == row['size']]
            dominated = same_size[
                (same_size['Phi_norm'] >= row['Phi_norm']) &
                (same_size['delta_M0'] >= row['delta_M0']) &
                (same_size.index != i)
            ]
            if len(dominated) > 0:
                df.loc[i, 'dominated'] = True
        return df
    
    def plot_frontier(self, df: pd.DataFrame):
        fig, ax = plt.subplots(figsize=(8, 6))
        colors = plt.cm.viridis(
            np.linspace(0, 1, df['size'].nunique())
        )
        
        for m, color in zip(sorted(df['size'].unique()), colors):
            subset = df[df['size'] == m]
            
            # Todos los paquetes de tamaño m
            ax.scatter(subset['Phi_norm'], subset['delta_M0'],
                    alpha=0.3, color=color, s=30)
            
            # Frontera de Pareto para tamaño m
            frontier = subset[~subset['dominated']].sort_values(
                'Phi_norm'
            )
            ax.plot(frontier['Phi_norm'], frontier['delta_M0'],
                color=color, linewidth=1, 
                label=f'|I|={m}', marker='o', markersize=4)
            
            # Etiquetar el óptimo de cada tamaño
            best = subset.loc[
                subset['Phi_norm'].idxmax()
            ]
            ax.annotate(best['package'], 
                    (best['Phi_norm'], best['delta_M0']),
                    fontsize=7, alpha=0.7)
        
        ax.set_xlabel(r'$\bar{\Phi}({I})$')
        ax.set_ylabel(r'$\Delta M_0({I})$')
        ax.legend(title='Tamaño del paquete')
        ax.grid(True, alpha=0.3)
        
        return fig