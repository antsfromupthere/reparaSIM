COMMON = dict(steps=10_000, seed_offset=42, gamma=0.7, tau=1.0e-3, actor_lr=3.9e-4, critic_lr=1.0e-4,
              batch_size=128, buffer_size=2750, actor_hidden=(200, 200), critic_hidden=(256, 256), alpha=0.27, device="cuda")

CONFIG = {
    (3, 49): dict(COMMON, time_limit=2.4),
    (6, 49): dict(COMMON, time_limit=5.6),
    (9, 49): dict(COMMON, time_limit=10.3),
    (6, 64): dict(COMMON, time_limit=9.7),
}
