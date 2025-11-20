# This file contains the core classes: `Advertiser`, `AuctionRunner`, and `Simulation`

import numpy as np
from typing import List, Dict, Tuple

class Advertiser:
    """
    Represents a single economic agent (advertiser) in the auction.
    """
    def __init__(self, agent_id: int, utilities: Dict[int, float], budget: float):
        """
        Initializes an Advertiser.

        Args:
            agent_id (int): Unique identifier for the agent.
            utilities (Dict[int, float]): Dictionary mapping keyword_id to u_ij.
            budget (float): The daily budget.
        """
        self.id = agent_id
        self.utilities = utilities
        self.budget = budget
        
        # R_i(t), the internal ROI parameter, initialized randomly
        self.roi_parameter = np.random.uniform(0.1, 0.5)
        self.daily_spend = 0.0

    def reset_daily_state(self):
        """Resets the daily spend at the beginning of a new day."""
        self.daily_spend = 0.0

    def update_roi_parameter(self, epsilon: float):
        """
        Updates the internal ROI parameter based on the day's performance.
        """
        # A small tolerance to handle floating point inaccuracies
        if self.daily_spend >= self.budget - 1e-9: # Budget exhausted
            self.roi_parameter *= np.exp(-epsilon)
        else: # Budget unspent
            self.roi_parameter = min(self.roi_parameter * np.exp(epsilon), 1.0)

class AuctionRunner:
    """
    Executes a full day of auctions for a single keyword.
    """
    def __init__(self, mechanism_type: str, is_stochastic: bool, delta: float):
        """
        Initializes the AuctionRunner.

        Args:
            mechanism_type (str): 'GFP' or 'GSP'.
            is_stochastic (bool): True for perturbed mechanism, False for deterministic.
            delta (float): Perturbation magnitude δ.
        """
        if mechanism_type not in ['GFP', 'GSP']:
            raise ValueError("Mechanism type must be 'GFP' or 'GSP'")
        self.mechanism_type = mechanism_type
        self.is_stochastic = is_stochastic
        self.delta = delta

    def run_daily_auctions(
        self,
        keyword_id: int,
        bidders: List[Advertiser],
        bids: Dict[int, float],
        query_volume: int,
        alphas: List[float]
    ) -> Tuple[float, float]:
        """
        Runs Q_j auctions for a single keyword over one day.

        Args:
            keyword_id (int): The ID of the keyword being auctioned.
            bidders (List[Advertiser]): All potential advertisers for this keyword.
            bids (Dict[int, float]): Dictionary mapping agent_id to their bid.
            query_volume (int): The number of impressions.
            alphas (List[float]): The slot CTR multipliers.

        Returns:
            Tuple[float, float]: Total revenue and efficiency generated for this keyword.
        """
        total_revenue = 0.0
        total_efficiency = 0.0
        num_slots = len(alphas)

        # Randomize the order of queries to avoid order effects
        for _ in range(query_volume):
            eligible_bidders = [b for b in bidders if b.daily_spend < b.budget]
            if not eligible_bidders:
                continue

            # Determine effective bids for ranking
            if self.is_stochastic:
                perturbed_bids = {
                    b.id: bids[b.id] * np.exp(-np.random.uniform(0, self.delta))
                    for b in eligible_bidders
                }
                ranking_bids = perturbed_bids
            else:
                ranking_bids = {b.id: bids[b.id] for b in eligible_bidders}

            # Sort bidders based on effective bids in descending order
            ranked_bidder_ids = sorted(
                ranking_bids.keys(), key=lambda aid: ranking_bids[aid], reverse=True
            )
            
            # Map for original bids for pricing
            original_bids_ranked = {bidder_id: bids[bidder_id] for bidder_id in ranked_bidder_ids}

            for k in range(min(num_slots, len(ranked_bidder_ids))):
                winner_id = ranked_bidder_ids[k]
                winner_obj = next(b for b in bidders if b.id == winner_id)
                
                if self.mechanism_type == 'GFP':
                    price_bid = original_bids_ranked[winner_id]
                else: # GSP
                    if k + 1 < len(ranked_bidder_ids):
                        next_highest_bidder_id = ranked_bidder_ids[k+1]
                        price_bid = original_bids_ranked[next_highest_bidder_id]
                    else:
                        price_bid = 0.0

                price = min(alphas[k] * price_bid, winner_obj.budget - winner_obj.daily_spend)

                # Update state
                winner_obj.daily_spend += price
                total_revenue += price
                
                # Accrue efficiency (utility)
                winner_utility_per_impression = winner_obj.utilities.get(keyword_id, 0)
                total_efficiency += winner_utility_per_impression * alphas[k]

        return total_revenue, total_efficiency


class Simulation:
    """
    Orchestrates a full simulation run for a given experimental configuration.
    """
    def __init__(self, config: Dict, run_seed: int, instance_id: int = 0):
        self.config = config
        self.run_seed = run_seed
        self.instance_id = instance_id
        np.random.seed(self.run_seed)

        self.advertisers: List[Advertiser] = []
        self.keywords: List[int] = []

    def setup_market(self):
        """Creates advertisers and keywords based on the configuration."""
        num_agents = self.config['num_agents']
        utility_dist = self.config['utility_dist']
        budget_dist = self.config['budget_dist']
        num_keywords = self.config['num_keywords']

        self.keywords = list(range(num_keywords))
        
        for i in range(num_agents):
            utilities = {}
            for j in self.keywords:
                if np.random.uniform() < self.config.get('bidding_probability', 1.0):
                    if callable(utility_dist):
                        utilities[j] = utility_dist()
                    else: # Constant utility
                         utilities[j] = utility_dist

            budget = budget_dist(i) if callable(budget_dist) else budget_dist
            
            self.advertisers.append(Advertiser(agent_id=i, utilities=utilities, budget=budget))

    def run(self) -> List[Dict]:
        """
        Runs the full simulation for the configured number of days.
        """
        results_log = []
        auction_runner = AuctionRunner(
            mechanism_type=self.config['mechanism_type'],
            is_stochastic=self.config['is_stochastic'],
            delta=self.config['delta']
        )

        for day in range(self.config['simulation_days']):
            for agent in self.advertisers:
                agent.reset_daily_state()

            all_bids = {
                (agent.id, kw_id): agent.roi_parameter * agent.utilities.get(kw_id, 0)
                for agent in self.advertisers for kw_id in agent.utilities
            }

            daily_total_revenue = 0.0
            daily_total_efficiency = 0.0

            for kw_id in self.keywords:
                bidders_for_kw = [a for a in self.advertisers if kw_id in a.utilities]
                bids_for_kw = {a.id: all_bids.get((a.id, kw_id), 0) for a in bidders_for_kw}
                
                revenue, efficiency = auction_runner.run_daily_auctions(
                    keyword_id=kw_id,
                    bidders=bidders_for_kw,
                    bids=bids_for_kw,
                    query_volume=self.config['query_volume'],
                    alphas=self.config['alphas']
                )
                daily_total_revenue += revenue
                daily_total_efficiency += efficiency

            for agent in self.advertisers:
                agent.update_roi_parameter(self.config['epsilon'])

            # Log data for this day
            day_data = {
                'instance_id': self.instance_id,
                'run_seed': self.run_seed,
                'mechanism': self.config['name'],
                'day': day,
                'total_revenue': daily_total_revenue,
                'total_efficiency': daily_total_efficiency
            }
            for agent in self.advertisers:
                day_data[f'agent_{agent.id}_R'] = agent.roi_parameter
                day_data[f'agent_{agent.id}_spend'] = agent.daily_spend
                day_data[f'agent_{agent.id}_budget'] = agent.budget # CRITICAL: Added for convergence check
                day_data[f'agent_{agent.id}_bid_kw0'] = all_bids.get((agent.id, 0), np.nan)
            
            results_log.append(day_data)

        return results_log