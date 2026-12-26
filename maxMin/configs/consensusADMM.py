COMMON = dict(penalty=100.0, max_outer=8000, max_inner=5000, outer_tolerance=1.0e-5, inner_tolerance=1.0e-4,
              enlarge=5.0)

CONFIG = {pair: dict(COMMON) for pair in ((3, 49), (6, 49), (9, 49), (6, 64))}
