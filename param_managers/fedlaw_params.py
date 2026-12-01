"""Default FedLAW settings from the authors' CIFAR experiments."""

fedlaw_params = {
    'alpha': 0.01,
    'beta': 0.0001,
    'sparsity_start_round': 8,
    'sparsity_end_round': 50,
    'final_active_ratio': None,
    'weight_cap': None,
    'weight_bound_slack': 0.05,
    'gram_diagonal': 1e-6,
}
