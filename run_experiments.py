# This script runs the simulations and saves the data
import pandas as pd
from pathlib import Path
from tqdm import tqdm
import time
import numpy as np

from main_components import Simulation
from config import rq1_config, rq2_config, rq3_config, mechanisms

# --- Configuration ---
# MASTER_SEED ensures that the entire set of experiments is reproducible.
# Change this one value to get a different set of random outcomes.
MASTER_SEED = 42

NUM_RUNS_RQ1_RQ2 = 150
NUM_INSTANCES_RQ3 = 150

# Create directories if they don't exist
Path("results").mkdir(exist_ok=True)

def run_rq1():
    print("--- Running Experiment for RQ1 ---")
    all_results = []
    
    config_base = rq1_config
    
    # Use a master seed to ensure this block is reproducible
    np.random.seed(MASTER_SEED)
    base_seed = np.random.randint(0, 2**32 - 1)

    for mech_idx, (mech_name, mech_params) in enumerate(mechanisms.items()):
        print(f"  Running mechanism: {mech_name}")
        config = {**config_base, **mech_params}
        for i in tqdm(range(NUM_RUNS_RQ1_RQ2), desc=f"  {mech_name}"):
            # Create a unique, deterministic, and valid seed for each run
            run_seed = (base_seed + mech_idx * NUM_RUNS_RQ1_RQ2 + i) % (2**32)
            
            sim = Simulation(config, run_seed=run_seed)
            sim.setup_market()
            results = sim.run()
            all_results.extend(results)
            
    df = pd.DataFrame(all_results)
    df.to_csv("results/rq1_results.csv", index=False)
    print("RQ1 results saved to results/rq1_results.csv")

def run_rq2():
    print("\n--- Running Experiment for RQ2 ---")
    all_results = []
    
    config_base = rq2_config

    np.random.seed(MASTER_SEED) # Use the same master seed for RQ2
    base_seed = np.random.randint(0, 2**32 - 1)
    
    for mech_idx, (mech_name, mech_params) in enumerate(mechanisms.items()):
        print(f"  Running mechanism: {mech_name}")
        config = {**config_base, **mech_params}
        for i in tqdm(range(NUM_RUNS_RQ1_RQ2), desc=f"  {mech_name}"):
            # Create a unique, deterministic, and valid seed for each run
            run_seed = (base_seed + mech_idx * NUM_RUNS_RQ1_RQ2 + i) % (2**32)

            sim = Simulation(config, run_seed=run_seed)
            sim.setup_market()
            results = sim.run()
            all_results.extend(results)
            
    df = pd.DataFrame(all_results)
    df.to_csv("results/rq2_results.csv", index=False)
    print("RQ2 results saved to results/rq2_results.csv")

def run_rq3():
    print("\n--- Running Experiment for RQ3 ---")
    all_results = []

    config_base = rq3_config
    
    np.random.seed(MASTER_SEED) # Use the same master seed for RQ3
    base_seed = np.random.randint(0, 2**32 - 1)

    for i in tqdm(range(NUM_INSTANCES_RQ3), desc="  Instances"):
        instance_id = i
        # Use a consistent seed for generating each market instance
        instance_seed = (base_seed + i) % (2**32)
        
        for mech_idx, (mech_name, mech_params) in enumerate(mechanisms.items()):
            # Use a different seed for the simulation run itself to vary stochastic behavior
            run_seed = (base_seed + i * len(mechanisms) + mech_idx) % (2**32)

            config = {**config_base, **mech_params}
            
            # Initialize with instance_seed to create the same market
            sim = Simulation(config, run_seed=instance_seed, instance_id=instance_id)
            sim.setup_market()
            
            # Re-seed the simulation run itself for unique stochastic outcomes
            sim.run_seed = run_seed 
            np.random.seed(run_seed)

            results = sim.run()
            all_results.extend(results)

    df = pd.DataFrame(all_results)
    df.to_csv("results/rq3_results.csv", index=False)
    print("RQ3 results saved to results/rq3_results.csv")

if __name__ == "__main__":
    run_rq1()
    run_rq2()
    run_rq3()
    print("\nAll experiments complete.")