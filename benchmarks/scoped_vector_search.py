"""Compare broad and narrow filters against the previous exact gather-and-sort path."""
import argparse
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from localmind.embeddings import normalize_vectors
from localmind.vector_index import LocalVectorIndex


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=30000)
    args = parser.parse_args()
    rng = np.random.default_rng(964)
    index = LocalVectorIndex()
    index.rebuild(list(range(args.rows)), rng.standard_normal((args.rows, 512), dtype=np.float32))
    groups = {i: str(i // 3) for i in index.ids}
    query = rng.standard_normal(512, dtype=np.float32)
    for fraction in (.02, .35, .85):
        allowed = set(rng.choice(args.rows, int(args.rows * fraction), replace=False).tolist())
        def reference():
            positions = np.asarray([index._positions[c] for c in allowed], dtype=np.intp)
            ids = np.asarray(index.ids, dtype=np.int64)[positions]
            scores = index._vectors[positions] @ normalize_vectors(query)[0]
            order = np.lexsort((ids, -scores))
            return index._select_targets(((int(ids[i]), float(scores[i])) for i in order), groups, 50, 4)
        def current():
            return index.search(query, limit=50, allowed_ids=allowed, target_groups=groups)
        times = [[], []]
        with threadpool_limits(limits=1):
            before, after = reference(), current()
            assert [i for i, _ in before] == [i for i, _ in after]
            np.testing.assert_allclose([s for _, s in before], [s for _, s in after], atol=1e-6)
            for k in range(27):
                for n in (k % 2, 1 - k % 2):
                    start = perf_counter()
                    (reference, current)[n]()
                    if k >= 3:
                        times[n].append((perf_counter() - start) * 1000)
        print(f"scope={fraction:.0%}  reference/current P50,P95 ms:",
              *[np.percentile(t, [50, 95]).round(2).tolist() for t in times])


if __name__ == "__main__":
    main()
