COMMON = dict(updates=100, phase_lr=4.077964950404589, power_lr=0.12502501831116455, momentum=0.995,
              momentum_final=0.881089317405937, power_momentum=0.8481026562022767,
              final_ratio=0.03216051089908347, anneal=2.6637940514511955, anneal_len=0.5601870787130616,
              log_weight=0.48552113523166895, log_len=0.49229729504158853, ema_decay=None, ema_milestones=(),
              qos_threshold=None)

CONFIG = {(L, N): dict(COMMON) for N in (49, 100) for L in range(1, 10)}
CONFIG[(6, 64)] = dict(COMMON)
