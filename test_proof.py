"""Check exact-integer MIR cut extraction and zero-trust proof verification on small dictionaries.

For random small dictionaries, computes the exact shortest complete sentence
(and shortest even-length complete sentence, when one exists) by Dijkstra over
(state, covered-word mask), runs parity cuts + MIR cuts from solve_optimal.py,
and verifies every cut and LP dual in exact arbitrary-precision integer
arithmetic via verify_proof.py (no solver called during verification).
"""
import heapq
import math
import random
import sys

import highspy
import numpy as np

import cuts as C
import lp as L
import solve_optimal as O
import verify_proof as V
from palgraph import Graph


def exact(g, inc, even_only=False):
    bit = {w: 1 << i for i, w in enumerate(sorted(inc))}
    full = (1 << len(bit)) - 1
    live = g.coreachable()
    dist = {(0, 0): 0}
    pq = [(0, 0, 0)]
    while pq:
        d, u, mask = heapq.heappop(pq)
        if d > dist[(u, mask)]:
            continue
        if mask == full and g.accept[u] and (not even_only or d % 2 == 0):
            return d
        for a in g.out(u):
            v = g.dst[a]
            if not live[v]:
                continue
            key = (v, mask | bit[g.lab[a]])
            nd = d + len(g.words[g.lab[a]])
            if nd < dist.get(key, math.inf):
                dist[key] = nd
                heapq.heappush(pq, (nd, v, key[1]))
    return None


def main():
    rng = random.Random(int(sys.argv[1]) if len(sys.argv) > 1 else 7)
    tested = had_gap = closed_by_mir = mir_total = even_checked = 0
    for _ in range(160):
        alpha = "ab" if rng.random() < 0.4 else "abc"
        d = {"".join(rng.choice(alpha) for _ in range(rng.randint(1, 5)))
             for _ in range(rng.randint(3, 9))}
        g = Graph(d)
        inc = g.includable()
        if len(inc) < 2:
            continue
        best = exact(g, inc)
        best_even = exact(g, inc, even_only=True)
        cols = L.build(g)
        lp, nstate, nword = L.to_highs(g, cols)
        lp_rows, row_types, row_rhs = O.build_base_rows(g, cols, nstate, nword)
        m = L.Model(lp)
        m.h.setOptionValue("simplex_strategy", 1)
        rc, parity_cuts = C.cutting_planes(g, cols, m, 10, lambda msg: None)
        index = C.Index(cols, g.n)
        for Sset, W in parity_cuts:
            idx, rhs = index.row(Sset, W)
            lp_rows.append((list(map(int, idx)), [1] * len(idx)))
            row_types.append("G")
            row_rhs.append(int(rhs))

        mir_cuts = []
        r = rc
        if math.ceil(r["objective"] - 1e-6) < best:
            had_gap += 1
            for _ in range(10):
                cg = O.extract_mir_cuts(m.h, lp_rows, row_types, row_rhs, r["x"],
                                        max_cuts=40, min_viol=0.005)
                if not cg:
                    break
                for cc, cv, crhs, proof, _ in cg:
                    m.h.addRow(float(crhs), highspy.kHighsInf, len(cc),
                               np.array(cc, dtype=np.int32), np.array(cv, dtype=np.float64))
                    lp_rows.append((cc, cv))
                    row_types.append("G")
                    row_rhs.append(int(crhs))
                    mir_cuts.append((cc, cv, int(crhs), proof))
                mir_total += len(cg)
                r = m.solve("simplex")
                assert r["status"] == "Optimal"
                if math.ceil(r["objective"] - 1e-6) == best:
                    closed_by_mir += 1
                    break

        # Zero-trust exact-integer replay of every parity & MIR cut + exact LP dual check
        ncol = len(cols["arc"])
        is_ret = cols["arc"] < 0
        cost = [int(c) for c in cols["cost"]]
        alive_all = [True] * ncol
        rep_rows, rep_types, rep_rhs = V._replay_cuts(g, cols, parity_cuts, mir_cuts, alive_all, log=None)
        ex_all, _, _ = V._check_dual(rep_rows, rep_types, rep_rhs, cost, is_ret, alive_all, r["row_dual"])
        assert math.ceil(ex_all) <= best, (d, float(ex_all), best)

        # Also check even-length warm-start bound when an even palindrome exists
        if best_even is not None:
            alive_even = V._even_alive(g, cols, log=None)
            for j in range(ncol):
                if not alive_even[j]:
                    m.h.changeColBounds(j, 0.0, 0.0)
            re = m.solve("simplex")
            if re["status"] == "Optimal":
                ex_even, _, _ = V._check_dual(rep_rows, rep_types, rep_rhs, cost, is_ret, alive_even, re["row_dual"])
                c_even = math.ceil(ex_even)
                lb_even = c_even + (c_even % 2)
                assert lb_even <= best_even, (d, float(ex_even), best_even)
                even_checked += 1

        tested += 1
    print(f"{tested} dictionaries: {had_gap} had gap after heuristic parity cuts, "
          f"{closed_by_mir} closed to exact by {mir_total} MIR cuts; "
          f"all {tested} all-flow and {even_checked} even-flow exact-integer dual proofs valid")


if __name__ == "__main__":
    main()
