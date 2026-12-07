"""Shared code for the paper

    M. Siddiq and R. S. Ali,
    "Fractional Hermite-Hadamard Inequalities and Gradient Descent beyond Convexity
     with Machine Learning".

Modules
-------
core          the formulas of the paper (weight family, constants, bounds, gradient descent)
paths         the output folders of the repository
plotting      one common figure style for all figures
interval      interval arithmetic and branch-and-bound (proof of Proposition 4.9)
interval_mv   centred mean-value interval form used by ``interval``
"""
__version__ = "1.0.0"
