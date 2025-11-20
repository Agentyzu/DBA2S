# This file defines all experimental configurations

import numpy as np

# --- Base Configuration ---
base_config = {
    'epsilon': 0.01,
    'delta': 0.1,
    'alphas': [1.0 / (k + 1) for k in range(3)],
    'query_volume': 1000,
}

# --- Configurations for RQ1 ---
rq1_config = {
    **base_config,
    'simulation_days': 500,
    'num_agents': 2,
    'num_keywords': 1,
    'alphas': [1.0], # Only 1 slot
    'utility_dist': 1.0, # Constant utility
    'budget_dist': 500.0, # Constant budget
}

# --- Configurations for RQ2 ---
rq2_config = {
    **base_config,
    'simulation_days': 4000,
    'num_agents': 20,
    'num_keywords': 10,
    'bidding_probability': 1/3,
    'utility_dist': lambda: np.random.uniform(0, 1),
    'budget_dist': lambda i: 3000.0 / (i + 1), # Power-law, i is 0-indexed
}

# --- Configurations for RQ3 ---
rq3_config = {
    **base_config,
    'simulation_days': 1000,
    'num_agents': 10,
    'num_keywords': 5,
    'bidding_probability': 1.0, # All agents bid on all keywords
    'utility_dist': lambda: np.random.uniform(0, 1),
    'budget_dist': lambda i: 3000.0 / (i + 1),
}

# --- Mechanism Definitions ---
# These will be merged with the experiment configs
mechanisms = {
    'GFP-Det':   {'name': 'GFP-Det', 'mechanism_type': 'GFP', 'is_stochastic': False},
    'GSP-Det':   {'name': 'GSP-Det', 'mechanism_type': 'GSP', 'is_stochastic': False},
    'GFP-Stoch': {'name': 'GFP-Stoch', 'mechanism_type': 'GFP', 'is_stochastic': True},
    'GSP-Stoch': {'name': 'GSP-Stoch', 'mechanism_type': 'GSP', 'is_stochastic': True},
}