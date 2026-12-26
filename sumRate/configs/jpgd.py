from configs.propNoQoS import CONFIG as PROPOSED

CONFIG = {pair: {key: PROPOSED[pair][key] for key in ("updates", "phase_lr", "power_lr", "final_ratio")}
          for pair in ((3, 49), (6, 49), (9, 49), (6, 64))}
