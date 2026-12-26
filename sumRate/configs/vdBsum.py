COMMON = dict(qos_threshold=1.0, max_outer=100, max_pdmm=50, max_ipdd=50, outer_tolerance=1.0e-4, tol=1.0e-6)

CONFIG = {(L, N): dict(COMMON) for N in (49, 100) for L in range(1, 10)}
