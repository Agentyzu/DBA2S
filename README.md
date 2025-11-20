# Simulation for "Daily Bidding-Adjusting Auction System: From Endogenous Chaos to Controlled Stability in Agentic Markets"

This codebase provides a complete simulation and analysis framework for the research paper on dynamical instabilities in agentic markets. 

## Project Structure

- `main_components.py`: Contains the core classes for the simulation (`Advertiser`, `AuctionRunner`, `Simulation`).
- `config.py`: Defines all experimental configurations for RQ1, RQ2, and RQ3 in a centralized location.
- `run_experiments.py`: The main script to execute all simulations and generate raw data. This script is computationally intensive.
- `analyze_results.py`: A separate script to process the raw data and generate all figures and tables for the paper.
- `results/`: This directory will be created automatically to store the output `.csv` data files.
- `figures/`: This directory will be created automatically to store the output `.png` figures.

## Setup

1.  Ensure you have Python 3.8 or newer installed.
2.  Create a virtual environment (recommended):
    ```bash
    python -m venv venv
    source venv/bin/activate  # On Windows, use `venv\Scripts\activate`
    ```
3.  Install the required libraries from `requirements.txt`:
    ```bash
    pip install numpy pandas matplotlib seaborn tqdm
    ```

## How to Run

The project is designed as a two-step process to ensure the separation between data generation and analysis.

### Step 1: Run Simulations and Generate Data

This step will run all experiments for RQ1, RQ2, and RQ3. **Warning: This process is computationally intensive and may take several hours to complete.**

```bash
python run_experiments.py
```

Upon completion, you will find the following files in the `results/` directory:
- `rq1_results.csv`
- `rq2_results.csv`
- `rq3_results.csv`

### Step 2: Analyze Data and Generate Figures

This step loads the CSV files generated in Step 1 and produces all the figures presented in the paper. This script runs very quickly.

```bash
python analyze_results.py
```

Upon completion, all figures will be saved as high-resolution PNG files in the `figures/` directory.