import fast_tsp


def solve_microbatch_order(distance_matrix, deterministic=False):
    """Return a locality-preserving camera tour.

    The production default retains fast_tsp's timed heuristic.  Deterministic
    tuning runs use the exact solver for the small CLM batches where it is
    cheap, and the deterministic greedy solver for larger batches.
    """

    if not deterministic:
        return fast_tsp.find_tour(distance_matrix, 0.001)
    if len(distance_matrix) <= 8:
        return fast_tsp.solve_tsp_exact(distance_matrix)
    return fast_tsp.greedy_nearest_neighbor(distance_matrix)
