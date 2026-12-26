COMMON = dict(max_outer=100, max_backtrack=100, max_iwf=100, tol=1.0e-6)

CONFIG = {(L, N): dict(COMMON) for N in (49, 100) for L in range(1, 10)}
