"""Frenet-frame / MPC lattice counterfactual replanner and safety critic."""

from wayframe.planner.frenet import obstacle_to_box, plan_ego_trajectory

__all__ = ["obstacle_to_box", "plan_ego_trajectory"]
