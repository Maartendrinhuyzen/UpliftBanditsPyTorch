PRESETS = {
    "CEVIB": {
        "bandit": {"model": "CEVIBNet", "loss": "orthogonal_loss"},
        "trainer": {"trainset_builder": "CevibDataset"},
    },
    "ZICEVIB": {
        "bandit": {"model": "ZICEVIBNet", "loss": "zi_orthogonal_loss"},
        "trainer": {"trainset_builder": "CevibDataset"},
    },
    "ZICEVIB_MiniLLM": {
        "bandit": {"model": "ZICEVIBNet", "loss": "zi_orthogonal_loss"},
        "trainer": {
            "trainset_builder": "CevibDataset",
            "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
        },
    },
    "Baseline": {
        "bandit": {"model": "RewardModel", "loss": "mse"},
        "trainer": {},
    },
    "ZIBaseline": {
        "bandit": {"model": "ZeroInflatedRewardModel", "loss": "zi_loss"},
        "trainer": {},
    },
    "CausalPFN": {
        "bandit": {"model": "CausalPFNRewardModel", "causal": False},
        "trainer": {"trainset_builder": "SampleDataset"},
    },
    "ZICausalPFN": {
        "bandit": {"model": "ZICausalPFNRewardModel", "causal": False, "loss": "zi_causalpfn"},
        "trainer": {"trainset_builder": "SampleDataset"},
    },
    "Baseline_MiniLLM": {
        "bandit": {"model": "RewardModel", "loss": "mse", "input_dim": 768},
        "trainer": {"embedding_model": "sentence-transformers/all-MiniLM-L6-v2"},
    },
    "CausalPFN_MiniLLM": {
        "bandit": {"model": "RewardModel", "loss": "mse", "input_dim": 768, "causal": True},
        "trainer": {
            "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
            "trainset_builder": "CausalPFNDataset",
        },
    },
}

BANDIT_HYPER_GRID = {
    "hidden_dim": [64, 128, 256],
    "num_layers": [1, 2, 3],
    "lr": [0.001, 0.0001, 0.00001],
}

CEVIB_HYPER_GRID = {
    "hidden_dim": [64, 128, 256],
    "num_layers": [1, 2, 3],
    "lr": [0.001, 0.0001, 0.00001],
    "z_dim": [16, 32, 64, 128],
    "beta": [1.0, 0.1, 0.01],
    "w_t": [0.3, 1.0, 3.0],
    "w_reg": [0.3, 1.0, 3.0],
    "w_ortho": [0.1, 0.3, 1.0],
    "w_kl": [1e-4, 1e-3, 1e-2],
}

ZICEVIB_HYPER_GRID = {
    "hidden_dim": [64, 128, 256],
    "num_layers": [1, 2, 3],
    "lr": [0.001, 0.0001, 0.00001],
    "z_dim": [16, 32, 64, 128],
    "beta": [1.0, 0.1, 0.01],
    "w_zi": [0.3, 1.0, 3.0, 10.0],
    # Treatment-assignment BCE weight
    "w_t": [0.3, 1.0, 3.0],
    # Factual regression (MSE) weight
    "w_t": [0.3, 1.0, 3.0],
    "w_reg": [0.3, 1.0, 3.0],
    "w_ortho": [0.1, 0.3, 1.0],
    "w_kl": [1e-4, 1e-3, 1e-2],
}

ZICEVIB_HYPER_GRID = {
    "hidden_dim": [64, 128, 256],
    "num_layers": [1, 2, 3],
    "lr": [0.001, 0.0001, 0.00001],
    "z_dim": [16, 32, 64, 128],
    "beta": [1.0, 0.1, 0.01],
    "w_zi": [0.3, 1.0, 3.0, 10.0],
    # Treatment-assignment BCE weight
    "w_t": [0.3, 1.0, 3.0],
    # Factual regression (MSE) weight
    "w_t": [0.3, 1.0, 3.0],
    "w_reg": [0.3, 1.0, 3.0],
    "w_ortho": [0.1, 0.3, 1.0],
    "w_kl": [1e-4, 1e-3, 1e-2],
}


TRAINER_HYPER_GRID = {
    "batch_size": [32, 64, 128],
}

TRAINING_PARAMS = {
    "log_progress": 1000,
    "off_policy_method": "ips",
    "seed": 1,
    "train_split": 0.875,
    "pretrain_epochs": 10,
    "run_baseline": False,
}

HYPERPARAMS_CANDIDATE = {"input_dim": 80, "epsilon": 0.0, "l1": 0.0001, "l2": 0.00001}
