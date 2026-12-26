COMMON = dict(updates=100, phase_lr=13.455123847177356, power_lr=0.002831372560208874, momentum=0.6804253596493098,
              momentum_final=None, power_momentum=None, final_ratio=1.0, anneal=0.0, anneal_len=1.0,
              log_weight=0.0, log_len=0.0, ema_decay=0.8, ema_milestones=(25, 50, 75, 100), qos_threshold=1.0,
              dual_lr=4.487383871437594, lambda_max=100.0)

CONFIG = {(L, N): dict(COMMON) for N in (49, 100) for L in range(1, 10)}
