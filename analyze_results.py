# This script loads the CSV data and generates all figures

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import numpy as np
from typing import List

# --- Setup ---
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette('colorblind')
Path("figures").mkdir(exist_ok=True)

# --- Helper Functions ---
def save_fig(fig, name: str):
    """Saves a figure to the figures directory."""
    fig.savefig(f"figures/{name}.png", dpi=300, bbox_inches='tight')
    plt.close(fig) # Close figure to free memory
    print(f"Figure saved to figures/{name}.png")

def process_wide_to_long(df: pd.DataFrame, num_agents: int, value_vars_templates: List[str]) -> pd.DataFrame:
    """
    Converts a wide-format DataFrame with per-agent columns to a long format.
    """
    id_vars = ['instance_id', 'run_seed', 'mechanism', 'day']
    
    df_long_list = []
    for template in value_vars_templates:
        value_vars = [template.format(i) for i in range(num_agents) if template.format(i) in df.columns]
        if not value_vars:
            continue
        
        value_name = '_'.join(template.split('_')[2:]) if len(template.split('_')) > 2 else template.split('_')[1]
        
        df_melted = df.melt(id_vars=id_vars, value_vars=value_vars,
                             var_name='agent_info', value_name=value_name)
        df_melted['agent_id'] = df_melted['agent_info'].str.extract(r'(\d+)').astype(int)
        df_melted.drop(columns='agent_info', inplace=True)
        df_long_list.append(df_melted)

    if not df_long_list:
        return pd.DataFrame()

    df_final = df_long_list[0]
    for i in range(1, len(df_long_list)):
        df_final = pd.merge(df_final, df_long_list[i], on=['instance_id', 'run_seed', 'mechanism', 'day', 'agent_id'], how='outer')

    system_metrics = ['total_revenue', 'total_efficiency']
    if all(col in df.columns for col in system_metrics):
        df_final = pd.merge(df_final, df[id_vars + system_metrics].drop_duplicates(), on=id_vars, how='left')
    
    return df_final

# --- Analysis for RQ1 ---
def analyze_rq1():
    print("\n--- Analyzing RQ1 Results ---")
    try:
        df_wide = pd.read_csv("results/rq1_results.csv")
    except FileNotFoundError:
        print("ERROR: 'results/rq1_results.csv' not found. Please run 'run_experiments.py' first.")
        return
        
    df = process_wide_to_long(df_wide, num_agents=2, value_vars_templates=['agent_{}_bid_kw0'])
    df_agent0 = df[df['agent_id'] == 0]

    # --- Define a consistent font size hierarchy ---
    TITLE_FONT_SIZE = 18
    SUBPLOT_TITLE_FONT_SIZE = 15
    AXIS_LABEL_FONT_SIZE = 14
    LEGEND_TITLE_FONT_SIZE = 13
    LEGEND_LABEL_FONT_SIZE = 12
    TICK_LABEL_FONT_SIZE = 12

    # --- Create a Strategic Three-Panel Subplot for Bid Evolution ---
    fig1, (ax_main, ax_zoom_early, ax_zoom_late) = plt.subplots(
        3, 1, figsize=(12, 15), sharex=False, gridspec_kw={'height_ratios': [2, 1, 1]}
    )
    # fig1.suptitle('Figure 1: Bid Evolution in the Canonical Two-Agent System', fontsize=TITLE_FONT_SIZE, y=0.97)

    # --- Panel 1: Full 500-Day Trajectory (Global View) ---
    sns.lineplot(data=df_agent0, x='day', y='bid_kw0', hue='mechanism', ax=ax_main, errorbar='sd', legend=True)
    ax_main.set_title('(a) Full 500-Day Trajectory', fontsize=SUBPLOT_TITLE_FONT_SIZE)
    ax_main.set_xlabel('') 
    ax_main.set_ylabel('Bid for Keyword', fontsize=AXIS_LABEL_FONT_SIZE)
    ax_main.tick_params(axis='both', which='major', labelsize=TICK_LABEL_FONT_SIZE)
    ax_main.legend(title='Mechanism', title_fontsize=LEGEND_TITLE_FONT_SIZE, fontsize=LEGEND_LABEL_FONT_SIZE)

    # --- Panel 2: Early-Stage Zoom (Days 50-100) ---
    zoom_window_early = (150, 200)
    df_zoom1 = df_agent0[(df_agent0['day'] >= zoom_window_early[0]) & (df_agent0['day'] <= zoom_window_early[1])]
    
    sns.lineplot(data=df_zoom1, x='day', y='bid_kw0', hue='mechanism', ax=ax_zoom_early, errorbar='sd', legend=False)
    ax_zoom_early.set_title(f'(b) Early-Stage Dynamics: Onset of Chaos (Days {zoom_window_early[0]}-{zoom_window_early[1]})', fontsize=SUBPLOT_TITLE_FONT_SIZE)
    ax_zoom_early.set_xlabel('')
    ax_zoom_early.set_ylabel('Bid for Keyword', fontsize=AXIS_LABEL_FONT_SIZE)
    ax_zoom_early.tick_params(axis='both', which='major', labelsize=TICK_LABEL_FONT_SIZE)

    # --- Panel 3: Late-Stage Zoom (Days 400-450) ---
    zoom_window_late = (400, 450)
    df_zoom2 = df_agent0[(df_agent0['day'] >= zoom_window_late[0]) & (df_agent0['day'] <= zoom_window_late[1])]

    sns.lineplot(data=df_zoom2, x='day', y='bid_kw0', hue='mechanism', ax=ax_zoom_late, errorbar='sd', legend=False)
    ax_zoom_late.set_title(f'(c) Late-Stage Dynamics: Persistence of Chaos (Days {zoom_window_late[0]}-{zoom_window_late[1]})', fontsize=SUBPLOT_TITLE_FONT_SIZE)
    ax_zoom_late.set_xlabel('Day', fontsize=AXIS_LABEL_FONT_SIZE)
    ax_zoom_late.set_ylabel('Bid for Keyword', fontsize=AXIS_LABEL_FONT_SIZE)
    ax_zoom_late.tick_params(axis='both', which='major', labelsize=TICK_LABEL_FONT_SIZE)

    # --- Highlight Oscillations in Both Zoom Panels ---
    det_mechanisms = ['GFP-Det', 'GSP-Det']
    unique_mechs = list(df_agent0['mechanism'].unique())
    
    for ax_zoom, df_zoom in [(ax_zoom_early, df_zoom1), (ax_zoom_late, df_zoom2)]:
        for mech in det_mechanisms:
            mech_data = df_zoom[df_zoom['mechanism'] == mech]
            if not mech_data.empty:
                color_idx = unique_mechs.index(mech)
                color = sns.color_palette('colorblind')[color_idx]
                ax_zoom.plot(mech_data['day'], mech_data['bid_kw0'], marker='o', linestyle='-', color=color, markersize=4, alpha=0.7)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    save_fig(fig1, 'figure_1_bid_evolution')

    # --- Figure 1b: Quantitative Analysis of Chaos in Deterministic Systems ---
    print("  Generating trajectory divergence plot (Lyapunov analysis) for deterministic cases...")
    
    from main_components import Simulation
    from config import rq1_config, mechanisms
    
    fig1b, (ax_dist, ax_ftle) = plt.subplots(1, 2, figsize=(18, 7))
    # fig1b.suptitle('Figure 1b: Sensitive Dependence on Initial Conditions in Deterministic Systems', fontsize=TITLE_FONT_SIZE)
    
    delta0 = 1e-9 # Initial separation
    
    # We now analyze BOTH deterministic mechanisms
    mechanisms_to_compare = {'GFP-Det': mechanisms['GFP-Det'],
                             'GSP-Det': mechanisms['GSP-Det']}
    
    # Use different linestyles to distinguish them
    linestyles = {'GFP-Det': '-', 'GSP-Det': '--'}
    colors = {'GFP-Det': 'C0', 'GSP-Det': 'C1'}

    for label, mech_params in mechanisms_to_compare.items():
        config = {**rq1_config, **mech_params}
        
        # --- Run original trajectory ---
        sim_orig = Simulation(config, run_seed=101)
        sim_orig.setup_market()
        for agent in sim_orig.advertisers: agent.roi_parameter = 0.2
        results_orig = sim_orig.run()
        df_orig = pd.DataFrame(results_orig)
        # print(df_orig)
        # return

        # --- Run perturbed trajectory ---
        sim_pert = Simulation(config, run_seed=101)
        sim_pert.setup_market()
        for i, agent in enumerate(sim_pert.advertisers):
            agent.roi_parameter = 0.2 + (delta0 if i == 0 else 0)
            # agent.roi_parameter = 0.2 + delta0
        results_pert = sim_pert.run()
        df_pert = pd.DataFrame(results_pert)

        # --- Calculate and Plot Divergence ---
        r_cols = [f'agent_{i}_R' for i in range(config['num_agents'])]
        dist = np.linalg.norm(df_pert[r_cols].values - df_orig[r_cols].values, axis=1)
        # dist = np.maximum(dist, 1e-16)
        
        # Plot Log-Distance
        ax_dist.plot(df_orig['day'], np.log(dist), label=label, lw=2.5, 
                     linestyle=linestyles[label], color=colors[label])

        # Plot FTLE
        t = df_orig['day'].values + 1
        # ftle = (1/t) * np.log(dist / delta0)
        # print(delta0)
        # print(dist[0])
        ftle = (1/t) * np.log(dist / dist[0])
        ax_ftle.plot(t, ftle, label=label, lw=2.5, 
                     linestyle=linestyles[label], color=colors[label])

    # Formatting for Log-Distance Plot
    ax_dist.set_title('(a) Logarithm of Trajectory Separation', fontsize=SUBPLOT_TITLE_FONT_SIZE)
    ax_dist.set_xlabel('Day', fontsize=AXIS_LABEL_FONT_SIZE)
    ax_dist.set_ylabel('ln(||R\'(t) - R(t)||)', fontsize=AXIS_LABEL_FONT_SIZE)
    ax_dist.legend(title='Mechanism', fontsize=LEGEND_LABEL_FONT_SIZE)
    ax_dist.tick_params(labelsize=TICK_LABEL_FONT_SIZE)
    ax_dist.text(0.05, 0.9, 'Exponential Growth about |R\'(t) - R(t)|', transform=ax_dist.transAxes, 
                      fontsize=14, bbox=dict(boxstyle='round', fc='wheat', alpha=0.3))

    # Formatting for FTLE Plot
    ax_ftle.set_title('(b) Finite-Time Lyapunov Exponent (FTLE) Estimate', fontsize=SUBPLOT_TITLE_FONT_SIZE)
    ax_ftle.set_xlabel('Day', fontsize=AXIS_LABEL_FONT_SIZE)
    ax_ftle.set_ylabel('λ(t)', fontsize=AXIS_LABEL_FONT_SIZE)
    ax_ftle.axhline(0, color='k', linestyle=':', lw=1.5, label='Stability Threshold (λ=0)')
    ax_ftle.legend(title='Mechanism', fontsize=LEGEND_LABEL_FONT_SIZE)
    ax_ftle.tick_params(labelsize=TICK_LABEL_FONT_SIZE)
    ax_ftle.text(0.05, 0.9, 'Converges to λ > 0', transform=ax_ftle.transAxes, 
                      fontsize=14, bbox=dict(boxstyle='round', fc='wheat', alpha=0.3))
    
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    save_fig(fig1b, 'figure_1b_lyapunov_analysis')


    # --- Figure 2 for Revenue (with consistent font sizes) ---
    fig2, ax2 = plt.subplots(figsize=(10, 6))
    df_revenue = df_wide[['day', 'mechanism', 'total_revenue']].groupby(['day', 'mechanism']).mean(numeric_only=True).reset_index()
    sns.lineplot(data=df_revenue, x='day', y='total_revenue', hue='mechanism', ax=ax2, errorbar=None)
    # ax2.set_title('Figure 2: Auctioneer Revenue in the Canonical Two-Agent System', fontsize=TITLE_FONT_SIZE)
    ax2.set_xlabel('Day', fontsize=AXIS_LABEL_FONT_SIZE)
    ax2.set_ylabel('Daily Revenue ($)', fontsize=AXIS_LABEL_FONT_SIZE)
    ax2.tick_params(axis='both', which='major', labelsize=TICK_LABEL_FONT_SIZE)
    ax2.legend(title='Mechanism', title_fontsize=LEGEND_TITLE_FONT_SIZE, fontsize=LEGEND_LABEL_FONT_SIZE)
    save_fig(fig2, 'figure_2_revenue')

# --- Analysis for RQ2 ---
def analyze_rq2():
    print("\n--- Analyzing RQ2 Results ---")
    try:
        df_wide = pd.read_csv("results/rq2_results.csv")
    except FileNotFoundError:
        print("ERROR: 'results/rq2_results.csv' not found. Please run 'run_experiments.py' first.")
        return

    # --- Define a consistent font size hierarchy ---
    TITLE_FONT_SIZE = 18
    SUBPLOT_TITLE_FONT_SIZE = 15
    AXIS_LABEL_FONT_SIZE = 14
    LEGEND_TITLE_FONT_SIZE = 12
    LEGEND_LABEL_FONT_SIZE = 10 # Adjusted for clarity inside smaller plots
    TICK_LABEL_FONT_SIZE = 12

    df = process_wide_to_long(df_wide, num_agents=20, value_vars_templates=['agent_{}_bid_kw0'])
    mechanisms_list = ['GFP-Det', 'GSP-Det', 'GFP-Stoch', 'GSP-Stoch']
    
    # --- Step 1: Principled Selection of a Representative Run for EACH Mechanism ---
    representative_seeds = {}
    all_scores_dfs = {}

    print("  Selecting representative run for each mechanism...")
    for mech_name in mechanisms_list:
        df_mech = df[df['mechanism'] == mech_name]
        instability_scores = {}
        df_bids = df_mech[df_mech['bid_kw0'].notna()]
        if df_bids.empty:
            print(f"    - WARNING: No bidding data found for {mech_name}. Skipping.")
            continue
        for run_seed, group in df_bids.groupby('run_seed'):
            top_bidders_daily = group.loc[group.groupby('day')['bid_kw0'].idxmax()]
            rank_changes = (top_bidders_daily['agent_id'].diff() != 0).sum()
            instability_scores[run_seed] = rank_changes
        
        scores_df = pd.DataFrame(list(instability_scores.items()), columns=['run_seed', 'instability_score'])
        all_scores_dfs[mech_name] = scores_df
        
        median_score = scores_df['instability_score'].median()
        representative_row = scores_df.iloc[(scores_df['instability_score'] - median_score).abs().argsort()[:1]]
        rep_seed = representative_row['run_seed'].iloc[0]
        rep_score = representative_row['instability_score'].iloc[0]
        
        representative_seeds[mech_name] = rep_seed
        print(f"    - {mech_name}: Chosen Seed={rep_seed} (Score: {rep_score}, Median: {median_score:.1f})")

    # --- Figure 3: Justification for Representative Run Selection (2x2 Grid) ---
    fig3, axes3 = plt.subplots(2, 2, figsize=(16, 10), sharey=False)
    # fig3.suptitle('Figure 3: Distribution of Instability Scores to Select Representative Runs', fontsize=TITLE_FONT_SIZE)
    
    for i, mech_name in enumerate(mechanisms_list):
        ax = axes3.flat[i]
        scores_df = all_scores_dfs.get(mech_name)
        if scores_df is None: continue
        
        median_score = scores_df['instability_score'].median()
        rep_seed = representative_seeds[mech_name]
        rep_score = scores_df[scores_df['run_seed'] == rep_seed]['instability_score'].iloc[0]

        sns.histplot(data=scores_df, x='instability_score', bins=20, kde=True, ax=ax, color='skyblue' if 'Det' in mech_name else 'lightgreen')
        ax.axvline(median_score, color='r', linestyle='--', lw=2, label=f'Median ({median_score:.1f})')
        ax.axvline(rep_score, color='g', linestyle='-', lw=3, label=f'Chosen Run ({rep_score})')

        dict_index_mech = {"GFP-Det":"(a) GFP-Det", "GSP-Det":"(b) GSP-Det", "GFP-Stoch":"(c) GFP-Stoch", "GSP-Stoch":"(d) GSP-Stoch"}
        ax.set_title(dict_index_mech[mech_name], fontsize=SUBPLOT_TITLE_FONT_SIZE)
        ax.set_xlabel('Instability Score', fontsize=AXIS_LABEL_FONT_SIZE)
        ax.set_ylabel('Count of Runs', fontsize=AXIS_LABEL_FONT_SIZE)
        ax.legend()

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    save_fig(fig3, 'figure_3_instability_distribution')

    # --- Figure 4: The Core Trajectory Comparison (with Correct, Local Legends) ---
    fig4, axes4 = plt.subplots(2, 2, figsize=(20, 14), sharex=True, sharey=True)
    # fig4.suptitle('Figure 4: Bid Trajectories on Keyword 0 in Representative Runs', fontsize=TITLE_FONT_SIZE, y=0.95)
    
    # Create a consistent color map for all possible agents
    num_total_agents = df['agent_id'].max() + 1
    palette = plt.get_cmap('viridis', num_total_agents)
    color_map = {i: palette(i / (num_total_agents -1)) for i in range(num_total_agents)}
    
    for i, mech_name in enumerate(mechanisms_list):
        ax = axes4.flat[i]
        rep_seed = representative_seeds.get(mech_name)
        if rep_seed is None: continue

        df_run = df[df['run_seed'] == rep_seed]
        data_subset = df_run[df_run['mechanism'] == mech_name]
        
        participating_agents = sorted(data_subset[data_subset['bid_kw0'].notna()]['agent_id'].unique())
        
        # Manually plot each agent's line to ensure legend correctness
        for agent_id in participating_agents:
            agent_data = data_subset[data_subset['agent_id'] == agent_id]
            ax.plot(agent_data['day'], agent_data['bid_kw0'], color=color_map[agent_id], 
                    label=f"Agent {agent_id}", lw=1.5)
        
        dict_index_mech = {"GFP-Det":"(a) GFP-Det", "GSP-Det":"(b) GSP-Det", "GFP-Stoch":"(c) GFP-Stoch", "GSP-Stoch":"(d) GSP-Stoch"}
        ax.set_title(dict_index_mech[mech_name], fontsize=SUBPLOT_TITLE_FONT_SIZE)
        ax.tick_params(axis='both', which='major', labelsize=TICK_LABEL_FONT_SIZE)
        
        # Create a local legend for THIS subplot only
        leg = ax.legend(title='Agent ID', prop={'size': LEGEND_TITLE_FONT_SIZE})
        plt.setp(leg.get_texts(), fontsize=LEGEND_LABEL_FONT_SIZE)

    # Common labels
    for ax in axes4.flat:
        ax.label_outer()
    
    fig4.text(0.5, 0.04, 'Day', ha='center', va='center', fontsize=AXIS_LABEL_FONT_SIZE)
    fig4.text(0.04, 0.5, 'Bid on Keyword 0', ha='center', va='center', rotation='vertical', fontsize=AXIS_LABEL_FONT_SIZE)

    plt.tight_layout(rect=[0.05, 0.05, 1, 0.93])
    save_fig(fig4, 'figure_4_bid_trajectories_grid')

    # --- Figure 5: System-Wide Performance (with Individual Legends) ---
    fig5, axes5 = plt.subplots(1, 2, figsize=(18, 7), sharey=False)
    fig5.suptitle('Figure 5: Average Performance in High-Dimensional System', fontsize=TITLE_FONT_SIZE)
    
    df_perf = df_wide.groupby(['day', 'mechanism'])[['total_revenue', 'total_efficiency']].mean().reset_index()
    
    # Subplot 1: Market Efficiency
    sns.lineplot(data=df_perf, x='day', y='total_efficiency', hue='mechanism', ax=axes5[0], lw=2, legend='full')
    axes5[0].set_title('Market Efficiency', fontsize=SUBPLOT_TITLE_FONT_SIZE)
    axes5[0].set_xlabel('Day', fontsize=AXIS_LABEL_FONT_SIZE)
    axes5[0].set_ylabel('Average Total Daily Utility', fontsize=AXIS_LABEL_FONT_SIZE)
    axes5[0].tick_params(axis='both', which='major', labelsize=TICK_LABEL_FONT_SIZE)
    leg1 = axes5[0].get_legend()
    leg1.set_title('Mechanism', prop={'size': LEGEND_TITLE_FONT_SIZE})
    plt.setp(leg1.get_texts(), fontsize=LEGEND_LABEL_FONT_SIZE)
    
    # Subplot 2: Auctioneer Revenue
    sns.lineplot(data=df_perf, x='day', y='total_revenue', hue='mechanism', ax=axes5[1], lw=2, legend='full')
    axes5[1].set_title('Auctioneer Revenue', fontsize=SUBPLOT_TITLE_FONT_SIZE)
    axes5[1].set_xlabel('Day', fontsize=AXIS_LABEL_FONT_SIZE)
    axes5[1].set_ylabel('Average Total Daily Revenue ($)', fontsize=AXIS_LABEL_FONT_SIZE)
    axes5[1].tick_params(axis='both', which='major', labelsize=TICK_LABEL_FONT_SIZE)
    leg2 = axes5[1].get_legend()
    leg2.set_title('Mechanism', prop={'size': LEGEND_TITLE_FONT_SIZE})
    plt.setp(leg2.get_texts(), fontsize=LEGEND_LABEL_FONT_SIZE)
    
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    save_fig(fig5, 'figure_5_average_performance')

# --- Analysis for RQ3 ---
def analyze_rq3():
    print("\n--- Analyzing RQ3 Results ---")
    try:
        df_wide = pd.read_csv("results/rq3_results_old.csv")
    except FileNotFoundError:
        print("ERROR: 'results/rq3_results.csv' not found. Please run 'run_experiments.py' first.")
        return

    # --- Define a consistent font size hierarchy ---
    TITLE_FONT_SIZE = 18
    SUBPLOT_TITLE_FONT_SIZE = 15
    AXIS_LABEL_FONT_SIZE = 14
    LEGEND_TITLE_FONT_SIZE = 13
    LEGEND_LABEL_FONT_SIZE = 12
    TICK_LABEL_FONT_SIZE = 12
    BAR_LABEL_FONT_SIZE = 11
    
    # --- Data Preparation ---
    num_agents = 10
    df = process_wide_to_long(df_wide, num_agents=num_agents, value_vars_templates=['agent_{}_R', 'agent_{}_spend', 'agent_{}_budget'])

    gamma = 0.1
    df['is_stable'] = ((df['R'] >= 1 - gamma) | (df['spend'] >= (1 - gamma) * df['budget'] - 1e-9)).astype(int)

    # --- Figure 6: Evolution of Average Convergence (Unchanged) ---
    fig6, ax6 = plt.subplots(figsize=(12, 7))
    
    convergence_per_run_daily = df.groupby(['instance_id', 'run_seed', 'day', 'mechanism'])['is_stable'].sum().reset_index()
    convergence_per_run_daily['percentage_stable'] = (convergence_per_run_daily['is_stable'] / num_agents) * 100
    convergence_over_time = convergence_per_run_daily.groupby(['day', 'mechanism'])['percentage_stable'].mean().reset_index()

    sns.lineplot(data=convergence_over_time, x='day', y='percentage_stable', hue='mechanism', ax=ax6, lw=2.5,
                 hue_order=['GFP-Det', 'GSP-Det', 'GFP-Stoch', 'GSP-Stoch'])
    
    # ax6.set_title('Figure 6: Evolution of Average System Stability', fontsize=TITLE_FONT_SIZE)
    ax6.set_xlabel('Day', fontsize=AXIS_LABEL_FONT_SIZE)
    # ax6.set_ylabel('Average Percentage of Converged Agents (%)', fontsize=AXIS_LABEL_FONT_SIZE)
    ax6.set_ylabel('Average Convergence Rate (%)', fontsize=AXIS_LABEL_FONT_SIZE)
    ax6.tick_params(axis='both', which='major', labelsize=TICK_LABEL_FONT_SIZE)
    ax6.legend(title='Mechanism', title_fontsize=LEGEND_TITLE_FONT_SIZE, fontsize=LEGEND_LABEL_FONT_SIZE)
    ax6.set_ylim(-5, 105)
    
    save_fig(fig6, 'figure_6_average_convergence')

    # --- Figure 7: Distribution of Final-State Convergence (Violin Plot) ---
        # 1. Calculate number of stable agents per run, per day
    convergence_per_run = df.groupby(['instance_id', 'run_seed', 'day', 'mechanism'])['is_stable'].sum().reset_index()
    # 2. Convert to percentage for that run
    convergence_per_run['percentage_stable'] = (convergence_per_run['is_stable'] / num_agents) * 100
    # 3. Now, average these percentages across all runs/instances for each day
    convergence_over_time = convergence_per_run.groupby(['day', 'mechanism'])['percentage_stable'].mean().reset_index()
    last_day = df['day'].max()
    df_final_runs = convergence_per_run[convergence_per_run['day'] == last_day]
    
    fig7, ax7 = plt.subplots(figsize=(12, 8))
    sns.violinplot(data=df_final_runs, x='mechanism', y='is_stable', ax=ax7,
                   order=['GFP-Det', 'GSP-Det', 'GFP-Stoch', 'GSP-Stoch'], inner='quartile', cut=0)
    
    # ax7.set_title('Figure 7: Distribution of Final Convergence Rate Across 150 Instances', fontsize=TITLE_FONT_SIZE)
    ax7.set_xlabel('Mechanism', fontsize=AXIS_LABEL_FONT_SIZE)
    ax7.set_ylabel('Number of Converged Agents (out of 10)', fontsize=AXIS_LABEL_FONT_SIZE)
    ax7.tick_params(axis='both', which='major', labelsize=TICK_LABEL_FONT_SIZE)
    ax7.set_yticks(range(3, 11))
    
    save_fig(fig7, 'figure_7_convergence_violin')
    
    # Calculate for each instance/run/day if it met the thresholds
    convergence_per_run_daily['full_convergence'] = convergence_per_run_daily['is_stable'] == num_agents
    convergence_per_run_daily['high_convergence'] = convergence_per_run_daily['is_stable'] >= 0.9 * num_agents
    convergence_per_run_daily['substantial_convergence'] = convergence_per_run_daily['is_stable'] >= 0.8 * num_agents

    # Now, find the probability (percentage of instances) that meet these thresholds on each day
    threshold_prob_over_time = convergence_per_run_daily.groupby(['day', 'mechanism'])[
        ['substantial_convergence', 'high_convergence', 'full_convergence']
    ].mean().reset_index()

    # Convert probabilities to percentages
    threshold_prob_over_time['substantial_convergence'] *= 100
    threshold_prob_over_time['high_convergence'] *= 100
    threshold_prob_over_time['full_convergence'] *= 100
    
    # --- Plotting the 1x3 Grid with Individual, Internal Legends ---
    fig7, axes7 = plt.subplots(1, 3, figsize=(24, 7), sharey=True)
    # fig7.suptitle('Figure 7: Probability of Achieving Convergence Thresholds Over Time', fontsize=TITLE_FONT_SIZE)
    
    metrics = {
        '(a) Substantial Convergence (≥80% Convergence Rate)': 'substantial_convergence',
        '(b) High Convergence (≥90% Convergence Rate)': 'high_convergence',
        '(c) Full Convergence (100% Convergence Rate)': 'full_convergence'
    }
    
    hue_order = ['GFP-Det', 'GSP-Det', 'GFP-Stoch', 'GSP-Stoch']
    
    for ax, (title, y_col) in zip(axes7, metrics.items()):
        # Plot each subplot and explicitly ask for its own legend
        sns.lineplot(data=threshold_prob_over_time, x='day', y=y_col, hue='mechanism', 
                     ax=ax, lw=2.5, hue_order=hue_order, legend='full')
        
        ax.set_title(title, fontsize=SUBPLOT_TITLE_FONT_SIZE)
        ax.set_xlabel('Day', fontsize=AXIS_LABEL_FONT_SIZE)
        ax.tick_params(axis='both', which='major', labelsize=TICK_LABEL_FONT_SIZE)
        
        # Get the legend object created for THIS specific subplot and customize it
        leg = ax.get_legend()
        if leg:
            leg.set_title('Mechanism', prop={'size': LEGEND_TITLE_FONT_SIZE})
            plt.setp(leg.get_texts(), fontsize=LEGEND_LABEL_FONT_SIZE)
            # Place the legend in a consistent, clear location inside the plot
            # leg.set_loc('lower right')
            leg.set_loc('upper left')

    axes7[0].set_ylabel('Percentage of Instances (%)', fontsize=AXIS_LABEL_FONT_SIZE)
    axes7[0].set_ylim(-5, 105)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    save_fig(fig7, 'figure_7_convergence_thresholds')

    # --- Figure 8: Final-Day Convergence Bar Plot ---
    last_day = df['day'].max()
    # last_day = 999
    
    # *** CRITICAL FIX: Add .copy() to explicitly create a new DataFrame ***
    final_day_convergence = convergence_per_run_daily[convergence_per_run_daily['day'] == last_day].copy()
    
    # The following lines will now operate on a safe copy and will not raise a warning
    final_day_convergence['full_convergence'] = final_day_convergence['is_stable'] == num_agents
    final_day_convergence['high_convergence'] = final_day_convergence['is_stable'] >= 0.9 * num_agents
    final_day_convergence['substantial_convergence'] = final_day_convergence['is_stable'] >= 0.8 * num_agents
    
    summary_probs = final_day_convergence.groupby('mechanism')[
        ['substantial_convergence', 'high_convergence', 'full_convergence']
    ].mean().reset_index()
    
    summary_melted = summary_probs.melt(id_vars='mechanism', var_name='Threshold', value_name='Probability')
    summary_melted['Probability_pct'] = summary_melted['Probability'] * 100
    
    summary_melted['Threshold'] = summary_melted['Threshold'].map({
        'substantial_convergence': 'Substantial (≥80%)',
        'high_convergence': 'High (≥90%)',
        'full_convergence': 'Full (100%)'
    })
    
    fig8, ax8 = plt.subplots(figsize=(14, 8))
    
    sns.barplot(data=summary_melted, x='mechanism', y='Probability_pct', hue='Threshold', ax=ax8,
                order=['GFP-Det', 'GSP-Det', 'GFP-Stoch', 'GSP-Stoch'],
                palette='viridis')
    
    ax8.set_title('Figure 8: Final-Day Convergence Rate by Threshold', fontsize=TITLE_FONT_SIZE)
    # ... [Rest of Figure 8 formatting and bar labels are assumed correct] ...
    for patch in ax8.patches:
        height = patch.get_height()
        if height > 0:
            ax8.text(patch.get_x() + patch.get_width() / 2., height + 1,
                     f'{height:.1f}%', ha='center', va='bottom',
                     fontsize=BAR_LABEL_FONT_SIZE, color='black')

    save_fig(fig8, 'figure_8_final_convergence_barplot')
    #    The old table and histogram are now obsolete and removed.
    print("\nRQ3 analysis complete. Generated Figure 6 and Figure 7.")

# --- Analysis for RQ3 ---
def analyze_rq3_Comparison():
    print("\n--- Analyzing RQ3 Results ---")
    
    # --- Define a consistent font size hierarchy ---
    TITLE_FONT_SIZE = 18
    SUBPLOT_TITLE_FONT_SIZE = 15
    AXIS_LABEL_FONT_SIZE = 14
    LEGEND_TITLE_FONT_SIZE = 13
    LEGEND_LABEL_FONT_SIZE = 12
    TICK_LABEL_FONT_SIZE = 12
    BAR_LABEL_FONT_SIZE = 10

    # --- Helper Function for Calculating Final Day Summary ---
    def calculate_final_day_summary(df: pd.DataFrame, num_agents: int) -> pd.DataFrame:
        df_long = process_wide_to_long(df, num_agents=num_agents, value_vars_templates=['agent_{}_R', 'agent_{}_spend', 'agent_{}_budget'])
        gamma = 0.1
        df_long['is_stable'] = ((df_long['R'] >= 1 - gamma) | (df_long['spend'] >= (1 - gamma) * df_long['budget'] - 1e-9)).astype(int)
        
        last_day = df_long['day'].max()
        convergence_per_run_daily = df_long.groupby(['instance_id', 'run_seed', 'day', 'mechanism'])['is_stable'].sum().reset_index()
        
        final_day_convergence = convergence_per_run_daily[convergence_per_run_daily['day'] == last_day].copy()
        
        final_day_convergence['Full Convergence (100%)'] = (final_day_convergence['is_stable'] == num_agents).astype(float)
        final_day_convergence['High Convergence (≥90%)'] = (final_day_convergence['is_stable'] >= 0.9 * num_agents).astype(float)
        final_day_convergence['Substantial Convergence (≥80%)'] = (final_day_convergence['is_stable'] >= 0.8 * num_agents).astype(float)
        
        summary_probs = final_day_convergence.groupby('mechanism')[
            ['Substantial Convergence (≥80%)', 'High Convergence (≥90%)', 'Full Convergence (100%)']
        ].mean().reset_index()
        
        summary_melted = summary_probs.melt(id_vars='mechanism', var_name='Threshold', value_name='Probability')
        summary_melted['Probability_pct'] = summary_melted['Probability'] * 100
        return summary_melted

    # --- Load Data and Generate Summaries ---
    num_agents = 10
    summaries = []
    
    # Process 300-day data
    try:
        df_300 = pd.read_csv("results/rq3_results_old.csv")
        summary_300 = calculate_final_day_summary(df_300, num_agents)
        summary_300['Duration'] = '300 Days'
        summaries.append(summary_300)
        print("  Successfully processed 'rq3_results_old.csv' (300 Days).")
    except FileNotFoundError:
        print("  WARNING: 'results/rq3_results_old.csv' not found. Skipping 300-day plot.")

    # Process 1000-day data
    try:
        df_1000 = pd.read_csv("results/rq3_results.csv")
        summary_1000 = calculate_final_day_summary(df_1000, num_agents)
        summary_1000['Duration'] = '1000 Days'
        summaries.append(summary_1000)
        print("  Successfully processed 'rq3_results.csv' (1000 Days).")
    except FileNotFoundError:
        print("  WARNING: 'results/rq3_results.csv' not found. Skipping 1000-day plot.")

    if not summaries:
        print("  ERROR: No RQ3 data found to generate plots.")
        return

    # Combine summaries for plotting
    full_summary = pd.concat(summaries, ignore_index=True)

    # --- Figure 8: Final-Day Convergence Bar Plot (Side-by-Side Comparison) ---
    fig8, axes8 = plt.subplots(1, 2, figsize=(22, 9), sharey=True)
    # fig8.suptitle('Figure 8: Final-Day Convergence Rate by Threshold (300 vs 1000 Days)', fontsize=TITLE_FONT_SIZE)

    duration_map = {'300 Days': axes8[0], '1000 Days': axes8[1]}
    
    for duration, ax in duration_map.items():
        data_subset = full_summary[full_summary['Duration'] == duration]
        if data_subset.empty:
            ax.text(0.5, 0.5, 'Data Not Found', ha='center', va='center', fontsize=16, color='red')
            ax.set_title(f"Final-Day Convergence ({duration})", fontsize=SUBPLOT_TITLE_FONT_SIZE)
            continue
            
        sns.barplot(data=data_subset, x='mechanism', y='Probability_pct', hue='Threshold', ax=ax,
                    order=['GFP-Det', 'GSP-Det', 'GFP-Stoch', 'GSP-Stoch'],
                    hue_order=['Substantial Convergence (≥80%)', 'High Convergence (≥90%)', 'Full Convergence (100%)'],
                    palette='viridis')
        
        if(duration == '300 Days'):
            ax.set_title(f"(a) Final-Day Convergence Rate ({duration})", fontsize=SUBPLOT_TITLE_FONT_SIZE)
        else:
            ax.set_title(f"(b) Final-Day Convergence Rate ({duration})", fontsize=SUBPLOT_TITLE_FONT_SIZE)

        # ax.set_title(f"(a) Final-Day Convergence Rate ({duration})", fontsize=SUBPLOT_TITLE_FONT_SIZE)
        ax.set_xlabel('Mechanism', fontsize=AXIS_LABEL_FONT_SIZE)
        ax.set_ylabel('Percentage of Instances (%)' if ax == axes8[0] else '', fontsize=AXIS_LABEL_FONT_SIZE)
        ax.tick_params(axis='x', labelsize=TICK_LABEL_FONT_SIZE, rotation=10)
        ax.tick_params(axis='y', labelsize=TICK_LABEL_FONT_SIZE)
        ax.set_ylim(0, 110)
        ax.legend(title='Threshold', title_fontsize=LEGEND_TITLE_FONT_SIZE, fontsize=LEGEND_LABEL_FONT_SIZE)

        # Add bar labels
        for patch in ax.patches:
            height = patch.get_height()
            if height > 0:
                ax.text(patch.get_x() + patch.get_width() / 2., height + 1,
                         f'{height:.1f}%', ha='center', va='bottom',
                         fontsize=BAR_LABEL_FONT_SIZE, color='black')

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    save_fig(fig8, 'figure_8_final_convergence_comparison')
    
    print("\nRQ3 analysis complete. Generated Figure 8.")

if __name__ == "__main__":
    analyze_rq1()
    analyze_rq2()
    analyze_rq3()
    analyze_rq3_Comparison()
    print("\nAll analysis complete.")