from configs.propMaxMin import CONFIG as PROPOSED

CONFIG = {pair: {key: setting[key] for key in ("time_limit", "phase_lr", "power_lr")}
          for pair, setting in PROPOSED.items()}
