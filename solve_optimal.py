"""Find and independently prove the shortest complete palindromic sentence using only HiGHS.

    .venv/bin/python solve_optimal.py [--dict data/npdict.txt] [--out out/optimal_palindrome.txt]

No Gurobi, no NEOS, no trusting solver cutting planes or presolve:

1. Solve the base LP once with HiGHS IPM, then tighten it in the same HiGHS
   session via warm-started dual simplex:
   - heuristic parity cuts (cuts.py, 8 rounds)
   - exact-integer MIR cuts extracted directly from HiGHS's simplex basis
     inverse (getBasicVariables + getBasisInverseRowSparse), recording every
     integer multiplier so each cut is independently replayable in exact
     arbitrary-precision integer arithmetic.
   On npdict.txt this lifts the all-flow LP bound to 814,401.5000 (>= 814,402)
   in ~3 minutes from cold start.

2. In the same HiGHS session, close the 709 odd-leftover return arcs (which
   restricts to even-length sentences) and re-solve by warm-started dual
   simplex (~2 seconds, plus extra MIR rounds if needed). On npdict.txt this
   immediately reaches 814,405.0000 (even-length >= 814,406), proving every
   complete palindromic sentence has at least 814,403 letters.

3. Independently verify both lower-bound certificates via verify_proof.py in
   exact Python arbitrary-precision integer arithmetic (no solver called).

4. Find a complete sentence matching the certified lower bound (814,403) using
   MIR-guided iterative complementary-slackness unpinning in HiGHS:
   - Round 1 pins words settled identically across the 814,401.5 MIR LP
     vertices (x[j] >= 1, keeping all 427k arcs free for glue flow) and
     branches on the remaining unsettled words.
   - Subsequent rounds decompose the exact complementary-slackness gap
     (cost - 814,401.5) against the MIR LP dual, unpin a focused neighborhood
     around the handful of penalized words, and ask HiGHS for a strictly
     shorter flow via objective cutoff (avoiding HiGHS 1.16's near-optimal
     MIP-start presolve bug).

5. Check the resulting sentence by reversing the string and verifying every
   includable phrase is present, confirming len(sentence) == certified bound.
"""
import argparse
import gzip
import math
import os
import pickle
import time
from collections import defaultdict
from fractions import Fraction

import highspy
import numpy as np

import cuts as C
import lp as L
import shortest as S
import verify_proof as V
from palgraph import Graph, letters, load


def extract_mir_cuts(h, lp_rows, row_types, row_rhs, x, max_cuts=80, min_viol=0.02,
                     max_support=1500, max_denom=256):
    """Extract exact-integer MIR cuts from the current HiGHS simplex basis.

    For each fractional basic structural variable, reads its sparse basis
    inverse row u = B^{-T} e_p, quantizes multipliers to valid rationals
    over a common denominator `den`, aggregates into exact integers
        sum_j (num_j / den) x_j >= rhs_num / den,
    and applies the exact Mixed-Integer Rounding (MIR) step:
        num_j = q_j * den + r_j,  rhs_num = q_0 * den + r_0  (0 < r_0 < den)
        sum_j (r_0 * q_j + min(r_0, r_j)) x_j >= r_0 * (q_0 + 1).
    Dividing by gcd (and conservatively scaling down if any coeff > 10,000,
    rounding LHS up and RHS down) yields a compact exact-integer cut with an
    independently replayable derivation proof.
    """
    ncol = h.getNumCol()
    status, basic = h.getBasicVariables()
    if status != highspy.HighsStatus.kOk:
        return []
    basic = np.array(basic, dtype=np.int64)
    frac_rows = []
    for p, b in enumerate(basic):
        if 0 <= b < ncol:
            f = x[b] - math.floor(x[b] + 1e-9)
            if min_viol < f < 1.0 - min_viol:
                frac_rows.append((min(f, 1.0 - f), p, int(b), f))
    frac_rows.sort(reverse=True)

    cuts_out = []
    seen = set()
    for _, p, bcol, _ in frac_rows[:max_cuts * 4]:
        st, u_vals, nz, u_idx = h.getBasisInverseRowSparse(p)
        if st != highspy.HighsStatus.kOk or nz == 0 or nz > 2500:
            continue
        best_cut = None
        for sign in (1.0, -1.0):
            mults = {}
            for k in range(nz):
                r = int(u_idx[k])
                val = sign * float(u_vals[r])
                rt = row_types[r]
                if rt == "G":
                    fv = val - math.floor(val + 1e-10)
                    if 1e-8 < fv < 1.0 - 1e-8:
                        mults[r] = Fraction(fv).limit_denominator(max_denom)
                elif rt == "L":
                    nv = -val
                    fv = nv - math.floor(nv + 1e-10)
                    if 1e-8 < fv < 1.0 - 1e-8:
                        mults[r] = -Fraction(fv).limit_denominator(max_denom)
                else:
                    fv = val - round(val)
                    if abs(fv) > 1e-8:
                        mults[r] = Fraction(fv).limit_denominator(max_denom)
            if not mults:
                continue

            den = 1
            for mr in mults.values():
                den = math.lcm(den, mr.denominator)
                if den > 10**12:
                    break
            if den > 10**12:
                den = max_denom
                num_mults = {}
                for r, mr in mults.items():
                    rt = row_types[r]
                    if rt == "G":
                        nm = int(math.floor(float(mr) * den + 0.5))
                        if nm > 0:
                            num_mults[r] = nm
                    elif rt == "L":
                        nm = int(math.floor(float(-mr) * den + 0.5))
                        if nm > 0:
                            num_mults[r] = -nm
                    else:
                        nm = int(round(float(mr) * den))
                        if nm != 0:
                            num_mults[r] = nm
            else:
                num_mults = {r: int(mr * den) for r, mr in mults.items()}
            if not num_mults:
                continue

            agg = {}
            rhs_num = 0
            for r, nm in num_mults.items():
                rhs_num += nm * row_rhs[r]
                cols_r, vals_r = lp_rows[r]
                for c, cv in zip(cols_r, vals_r):
                    agg[c] = agg.get(c, 0) + nm * cv

            q0, r0 = divmod(rhs_num, den)
            if r0 == 0:
                continue

            cut_rhs = r0 * (q0 + 1)
            gg = cut_rhs
            raw_cols, raw_vals = [], []
            for c, num in agg.items():
                qj, rj = divmod(num, den)
                iv = r0 * qj + (r0 if rj >= r0 else rj)
                if iv != 0:
                    raw_cols.append(c)
                    raw_vals.append(iv)
                    gg = math.gcd(gg, abs(iv))
            if not raw_cols or len(raw_cols) > max_support:
                continue
            if gg > 1:
                cut_rhs //= gg
                raw_vals = [v // gg for v in raw_vals]
            max_v = max(abs(v) for v in raw_vals)
            scale = None
            if max_v > 10000:
                scale = max_v // 1000 + 1
                cut_rhs = cut_rhs // scale
                nc, nv = [], []
                for c, v in zip(raw_cols, raw_vals):
                    nv_i = -((-v) // scale)
                    if nv_i != 0:
                        nc.append(c); nv.append(nv_i)
                raw_cols, raw_vals = nc, nv
            lhs_val = sum(v * x[c] for c, v in zip(raw_cols, raw_vals))
            norm = max(1.0, float(r0 // gg) / (scale if scale else 1))
            viol = (cut_rhs - lhs_val) / norm
            if viol > min_viol and (best_cut is None or viol > best_cut[4]):
                best_cut = (raw_cols, raw_vals, int(cut_rhs), ("MIR", den, r0, num_mults), viol)

        if best_cut is not None:
            key = (best_cut[2], tuple(zip(best_cut[0][:10], best_cut[1][:10])), len(best_cut[0]))
            if key not in seen:
                seen.add(key)
                cuts_out.append(best_cut)
        if len(cuts_out) >= max_cuts:
            break
    return cuts_out


def build_base_rows(g, cols, nstate, nword):
    """Exact integer row representation matching lp.to_highs(g, cols)."""
    states, inc = cols["states"], cols["includable"]
    row_of_state = np.full(g.n, -1, dtype=np.int64)
    row_of_state[states] = np.arange(nstate)
    row_of_word = np.full(len(g.words), -1, dtype=np.int64)
    row_of_word[inc] = nstate + np.arange(nword)
    ret_row = nstate + nword
    nrow_base = ret_row + 1
    rows_c = [[] for _ in range(nrow_base)]
    rows_v = [[] for _ in range(nrow_base)]
    is_ret = cols["arc"] < 0
    for j in range(len(cols["arc"])):
        st = int(row_of_state[cols["tail"][j]])
        sh = int(row_of_state[cols["head"][j]])
        if st != sh:
            rows_c[st].append(j); rows_v[st].append(-1)
            rows_c[sh].append(j); rows_v[sh].append(1)
        if is_ret[j]:
            rows_c[ret_row].append(j); rows_v[ret_row].append(1)
        else:
            rw = int(row_of_word[cols["word"][j]])
            rows_c[rw].append(j); rows_v[rw].append(1)
    lp_rows = [(rows_c[i], rows_v[i]) for i in range(nrow_base)]
    row_types = ["E"] * nstate + ["G"] * nword + ["L"]
    row_rhs = [0] * nstate + [1] * nword + [1]
    return lp_rows, row_types, row_rhs


def solve_dual_certificates(g, cols, out_dir, heur_rounds=8, mir_rounds=12, t0=None):
    """Build both all-flow and even-flow zero-trust certificates in one HiGHS session."""
    t0 = t0 or time.time()
    lp, nstate, nword = L.to_highs(g, cols)
    lp_rows, row_types, row_rhs = build_base_rows(g, cols, nstate, nword)
    m = L.Model(lp)
    m.h.setOptionValue("simplex_strategy", 1)  # dual simplex warm-starts
    index = C.Index(cols, g.n)

    print("=== Phase 1: Base LP + parity cuts + exact-integer MIR cuts ===", flush=True)
    r = m.solve("ipm")
    assert r["status"] == "Optimal", r["status"]
    print(f"  base LP (IPM): {r['objective']:,.4f} [{time.time() - t0:.0f}s]", flush=True)

    # Heuristic parity cuts via warm-started dual simplex
    parity_cuts = []
    have = set()
    for k in range(1, heur_rounds + 1):
        rnd = C.Round(index, r["x"])
        found = rnd.separate()
        new = []
        for _, Sset, W in found:
            key = (frozenset(Sset), frozenset(W))
            if key not in have:
                have.add(key)
                new.append((Sset, W))
        if not new:
            break
        rows = [index.row(Sset, W) for Sset, W in new]
        m.add_rows(rows)
        for idx, rhs in rows:
            lp_rows.append((list(map(int, idx)), [1] * len(idx)))
            row_types.append("G")
            row_rhs.append(int(rhs))
        parity_cuts.extend(new)
        r = m.solve("simplex")
        assert r["status"] == "Optimal", r["status"]
        print(f"  parity round {k:2d} (+{len(new):3d}): obj={r['objective']:,.4f} [{time.time() - t0:.0f}s]",
              flush=True)

    # Exact-integer MIR cuts on all flows
    mir_cuts = []
    snapshots = []
    stalled = 0
    prev_obj = r["objective"]
    for k in range(1, mir_rounds + 1):
        cg = extract_mir_cuts(m.h, lp_rows, row_types, row_rhs, r["x"], max_cuts=80, min_viol=0.02)
        if not cg:
            print(f"  MIR round {k:2d}: no violated cuts left [{time.time() - t0:.0f}s]", flush=True)
            break
        for cc, cv, crhs, proof, _ in cg:
            m.h.addRow(float(crhs), highspy.kHighsInf, len(cc),
                       np.array(cc, dtype=np.int32), np.array(cv, dtype=np.float64))
            lp_rows.append((cc, cv))
            row_types.append("G")
            row_rhs.append(int(crhs))
            mir_cuts.append((cc, cv, int(crhs), proof))
        r = m.solve("simplex")
        assert r["status"] == "Optimal", r["status"]
        frac = int((np.abs(r["x"] - np.round(r["x"])) > 1e-6).sum())
        print(f"  MIR round {k:2d} (+{len(cg):2d}): obj={r['objective']:,.4f} "
              f"(LB={math.ceil(r['objective'] - 1e-6):,}), frac={frac:,} [{time.time() - t0:.0f}s]",
              flush=True)
        if r["objective"] > prev_obj + 1e-5:
            stalled = 0
            snapshots = [r["x"].copy()]
            prev_obj = r["objective"]
        else:
            stalled += 1
            snapshots.append(r["x"].copy())
            if stalled >= 2:
                break

    # Save all-flow certificate
    cert_all_pkl = os.path.join(out_dir, "cert_all.pkl")
    cert_all_npz = os.path.join(out_dir, "cert_all_lp.npz")
    with open(cert_all_pkl, "wb") as f:
        pickle.dump({"even": False, "derived_before_even": False,
                     "parity_cuts": parity_cuts, "mir_cuts": mir_cuts}, f)
    np.savez_compressed(cert_all_npz, x=r["x"], objective=r["objective"],
                        row_dual=r["row_dual"], col_dual=r["col_dual"],
                        x_first=snapshots[0] if snapshots else r["x"])
    all_state = {
        "x_list": snapshots if snapshots else [r["x"].copy()],
        "x_final": r["x"].copy(),
        "objective": float(r["objective"]),
        "row_dual": r["row_dual"].copy(),
        "col_dual": r["col_dual"].copy(),
        "parity_cuts": list(parity_cuts),
        "mir_cuts": list(mir_cuts),
    }

    # Phase 1b: close odd-leftover return arcs in the same HiGHS session!
    is_ret = cols["arc"] < 0
    left = np.array([len(g.text[t]) for t in cols["tail"]])
    odd = np.nonzero(is_ret & (left % 2 == 1))[0]
    for j in odd:
        m.h.changeColBounds(int(j), 0.0, 0.0)
    r_even = m.solve("simplex")
    assert r_even["status"] == "Optimal", r_even["status"]
    print(f"  even-length warm-start ({len(odd):,} odd returns closed): "
          f"obj={r_even['objective']:,.4f} [{time.time() - t0:.0f}s]", flush=True)

    # Extra MIR rounds on even-length only if needed to exceed ceil(all_obj)
    even_mir_cuts = list(mir_cuts)
    derived_before_even = True
    target_even = math.ceil(all_state["objective"] - 1e-6)
    if r_even["objective"] <= target_even + 0.01:
        derived_before_even = False
        odd_set = set(int(j) for j in odd)
        lp_rows = [([c for c in cs if c not in odd_set], [v for c, v in zip(cs, vs) if c not in odd_set])
                   for cs, vs in lp_rows]
        for k in range(1, 8):
            cg = extract_mir_cuts(m.h, lp_rows, row_types, row_rhs, r_even["x"], max_cuts=80, min_viol=0.02)
            if not cg:
                break
            for cc, cv, crhs, proof, _ in cg:
                m.h.addRow(float(crhs), highspy.kHighsInf, len(cc),
                           np.array(cc, dtype=np.int32), np.array(cv, dtype=np.float64))
                lp_rows.append((cc, cv))
                row_types.append("G")
                row_rhs.append(int(crhs))
                even_mir_cuts.append((cc, cv, int(crhs), proof))
            r_even = m.solve("simplex")
            print(f"  even MIR round {k:2d} (+{len(cg):2d}): obj={r_even['objective']:,.4f} [{time.time() - t0:.0f}s]",
                  flush=True)
            if r_even["objective"] > target_even + 0.01:
                break

    cert_even_pkl = os.path.join(out_dir, "cert_even.pkl")
    cert_even_npz = os.path.join(out_dir, "cert_even_lp.npz")
    with open(cert_even_pkl, "wb") as f:
        pickle.dump({"even": True, "derived_before_even": derived_before_even,
                     "parity_cuts": parity_cuts, "mir_cuts": even_mir_cuts}, f)
    np.savez_compressed(cert_even_npz, x=r_even["x"], objective=r_even["objective"],
                        row_dual=r_even["row_dual"], col_dual=r_even["col_dual"])

    if derived_before_even:
        Q = 10**6
        comb_path = os.path.join(out_dir, "bound_certificate.pkl.gz")
        with gzip.open(comb_path, "wb") as f:
            pickle.dump({
                "Q": Q,
                "parity_cuts": parity_cuts,
                "mir_cuts": mir_cuts,
                "y_all": np.rint(all_state["row_dual"] * Q).astype(np.int64),
                "y_even": np.rint(r_even["row_dual"] * Q).astype(np.int64),
            }, f)

    return cert_all_pkl, cert_all_npz, cert_even_pkl, cert_even_npz, all_state


def solve_pinned_mip(g, cols, cut_rows_gen, pinned_cols, free_words,
                     time_limit=150.0, cutoff=None, odd_only=False, log=False):
    """Pin pinned_cols to x[j] >= 1 (keeping all 427k arcs free for continuous glue flow),
    require integrality on free_words' arcs, and include all parity + MIR cuts."""
    t0 = time.time()
    ncol = len(cols["arc"])
    lower = np.zeros(ncol, dtype=np.float64)
    lower[pinned_cols] = 1.0
    free_w_arr = np.array(sorted(free_words), dtype=np.int64)
    whole = np.isin(cols["word"], free_w_arr)

    model, _, _ = L.to_highs(g, cols, lower=lower)
    if odd_only:
        # Close all return arcs leaving even-length leftovers (plus level state E)
        # so every feasible flow has odd length.
        is_ret = cols["arc"] < 0
        left = np.array([len(g.text[t]) for t in cols["tail"]])
        even_ret = np.nonzero(is_ret & (left % 2 == 0))[0]
        upper = np.array(model.col_upper_, dtype=np.float64)
        upper[even_ret] = 0.0
        model.col_upper_ = upper
    model.integrality_ = [highspy.HighsVarType.kInteger if b else highspy.HighsVarType.kContinuous
                          for b in whole]
    m = L.Model(model, log=log, time_limit=time_limit)
    h = m.h
    inf = highspy.kHighsInf
    if odd_only:
        # Also force sum of remaining (odd-leftover) return arcs == 1 so flow cannot be level (even)!
        is_ret = cols["arc"] < 0
        left = np.array([len(g.text[t]) for t in cols["tail"]])
        odd_ret = np.nonzero(is_ret & (left % 2 == 1))[0].astype(np.int32)
        h.addRow(1.0, 1.0, len(odd_ret), odd_ret, np.ones(len(odd_ret)))
    if cut_rows_gen:
        starts = np.cumsum([0] + [len(c) for c, _, _ in cut_rows_gen[:-1]]).astype(np.int32)
        cidx = np.concatenate([c for c, _, _ in cut_rows_gen]).astype(np.int32)
        cval = np.concatenate([v for _, v, _ in cut_rows_gen]).astype(np.float64)
        clo = np.array([r for _, _, r in cut_rows_gen], dtype=np.float64)
        h.addRows(len(cut_rows_gen), clo, np.full(len(cut_rows_gen), inf), len(cidx),
                  starts, cidx, cval)

    h.setOptionValue("mip_lp_solver", "ipm")
    h.setOptionValue("mip_rel_gap", 0.0)
    h.setOptionValue("mip_abs_gap", 0.999)
    h.setOptionValue("mip_allow_restart", False)
    for name in ("root_reduced_cost", "rins", "rens"):
        h.setOptionValue("mip_heuristic_run_" + name, False)
    if cutoff is not None:
        h.setOptionValue("objective_bound", float(cutoff) + 0.5)

    h.run()
    info = h.getInfo()
    status = h.modelStatusToString(h.getModelStatus())
    if info.primal_solution_status != 2:
        print(f"    -> {status}, no improving flow (bound={info.mip_dual_bound:,.2f}, "
              f"nodes={info.mip_node_count:,}, {time.time() - t0:.1f}s)", flush=True)
        return None, None, info.mip_dual_bound

    sol_x = np.array(h.getSolution().col_value)
    if np.abs(sol_x - np.round(sol_x)).max() < 1e-5:
        x_int = np.round(sol_x).astype(np.int64)
    else:
        int_idx = np.nonzero(whole)[0]
        fixed = {int(j): float(round(sol_x[j])) for j in int_idx}
        x_int = S.whole_flow(g, cols, pinned_cols, solver="ipm", fixed=fixed)
    S.check_flow(g, cols, x_int)
    total = int((x_int * cols["cost"]).sum())
    print(f"    -> {status}, flow={total:,}, bound={info.mip_dual_bound:,.2f}, "
          f"nodes={info.mip_node_count:,} ({time.time() - t0:.1f}s)", flush=True)
    return x_int, total, info.mip_dual_bound


def find_optimal_flow(g, cols, all_state, target_lb, lb_even=None, max_iters=10, log_mip=False, t0=None):
    """MIR-guided iterative complementary-slackness unpinning to reach target_lb."""
    t0 = t0 or time.time()
    print(f"\n=== Phase 3: MIR-guided complementary-slackness unpinning (target {target_lb:,}) ===",
          flush=True)
    ncol = len(cols["arc"])
    tail, head, word, cost = cols["tail"], cols["head"], cols["word"], cols["cost"]
    arcs = cols["arc"] >= 0
    inc = cols["includable"]
    nstate, nword = len(cols["states"]), len(inc)

    x_final = all_state["x_final"]
    x_list = all_state["x_list"]
    lp_obj = all_state["objective"]
    row_dual = all_state["row_dual"]
    col_dual = all_state["col_dual"]
    rc = np.maximum(col_dual, 0.0)
    lam = np.zeros(len(g.words))
    lam[inc] = np.maximum(row_dual[nstate:nstate + nword], 0.0)
    gamma = np.maximum(row_dual[nstate + nword + 1:], 0.0)

    index = C.Index(cols, g.n)
    cut_rows_gen = []
    for Sset, W in all_state["parity_cuts"]:
        idx, rhs = index.row(Sset, W)
        cut_rows_gen.append((idx.astype(np.int32), np.ones(len(idx), dtype=np.int64), float(rhs)))
    for cc, cv, crhs, _ in all_state["mir_cuts"]:
        cut_rows_gen.append((np.array(cc, dtype=np.int32), np.array(cv, dtype=np.int64), float(crhs)))

    by_word = defaultdict(list)
    for j in range(ncol):
        if word[j] >= 0:
            by_word[int(word[j])].append(j)

    zrc_adj = defaultdict(list)
    for j in np.nonzero((rc < 1e-5) & arcs)[0]:
        zrc_adj[int(tail[j])].append((int(head[j]), int(word[j])))
        zrc_adj[int(head[j])].append((int(tail[j]), int(word[j])))

    # Round 1: consensus pinning across the 814,401.5 MIR LP vertices
    all_inc = set(int(w) for w in inc)
    best_first = {w: (f, j) for f, w, j in S.best_arcs(cols, x_list[0], all_inc)}
    best_last = {w: (f, j) for f, w, j in S.best_arcs(cols, x_final, all_inc)}
    pinned_1, free_1 = [], set()
    for w in inc:
        w = int(w)
        f1, j1 = best_first[w]
        f2, j2 = best_last[w]
        if f1 >= 1 - 1e-6 and f2 >= 1 - 1e-6 and j1 == j2:
            pinned_1.append(j2)
        else:
            free_1.add(w)
    if len(free_1) > 450:
        pinned_1 = [j for w, (f, j) in best_last.items() if f >= 1 - 1e-6]
        free_1 = {w for w, (f, j) in best_last.items() if f < 1 - 1e-6}

    print(f"  Round 1: pin {len(pinned_1):,} consensus words, free {len(free_1):,} unsettled words "
          f"[{time.time() - t0:.0f}s]", flush=True)
    x_best, obj_best, _ = solve_pinned_mip(g, cols, cut_rows_gen, pinned_1, free_1,
                                           time_limit=150.0, log=log_mip)
    assert x_best is not None, "Round 1 failed to find a feasible flow"
    if obj_best <= target_lb:
        return x_best, obj_best

    frac_words = set(int(w) for w in word[np.abs(x_final - np.round(x_final)) > 1e-6] if w >= 0)

    # Rounds 2+: complementary-slackness unpinning around penalized words
    # Schedule of (mode, max_deg, hops, word_cap, time_limit):
    # Start tight on active-flow neighbors, then widen smoothly through zero-rc graph.
    schedule = [
        ("active", 35, 2, 700, 150.0),
        ("zrc",    35, 2, 1600, 180.0),
        ("zrc",    50, 2, 3200, 210.0),
        ("zrc",    80, 2, 4200, 240.0),
        ("active", 60, 3, 2500, 210.0),
        ("zrc",   120, 3, 5000, 300.0),
    ]
    sched_idx = 0
    for it in range(2, max_iters + 2):
        if obj_best <= target_lb:
            break
        mode, max_deg, hops, word_cap, tlim = schedule[min(sched_idx, len(schedule) - 1)]

        arc_pen = rc * x_best
        cov_cur = np.bincount(word[arcs], weights=x_best[arcs], minlength=len(g.words))
        word_pen = np.zeros(len(g.words))
        word_pen[inc] = lam[inc] * np.maximum(cov_cur[inc] - 1, 0)
        pen_words = set(int(w) for w in inc if word_pen[w] > 1e-4)
        pen_cols = set(np.nonzero(arc_pen > 1e-4)[0].tolist())
        for j in pen_cols:
            if word[j] >= 0:
                pen_words.add(int(word[j]))
        for k, (cidx, cval, crhs) in enumerate(cut_rows_gen):
            if k < len(gamma) and gamma[k] > 1e-6:
                if float((x_best[cidx] * cval).sum()) - crhs > 1e-4:
                    for c in cidx:
                        if (x_best[c] > 0 or x_final[c] > 1e-6) and word[c] >= 0:
                            pen_words.add(int(word[c]))

        # Build active-flow adjacency if mode == "active", else use zrc_adj
        if mode == "active":
            act_cols = np.nonzero(((x_best > 0) | (x_final > 1e-6)) & arcs)[0]
            adj = defaultdict(list)
            for j in act_cols:
                adj[int(tail[j])].append((int(head[j]), int(word[j])))
                adj[int(head[j])].append((int(tail[j]), int(word[j])))
        else:
            adj = zrc_adj

        free_w = set(pen_words) | set(free_1)
        if sched_idx >= 1:
            free_w |= frac_words

        frontier = set()
        for j in pen_cols:
            for u in (int(tail[j]), int(head[j])):
                if 0 < len(adj[u]) <= max_deg and u != 0:
                    frontier.add(u)
        for w in pen_words:
            for j in by_word[w]:
                if x_best[j] > 0 or x_final[j] > 1e-5 or (mode == "zrc" and rc[j] <= 1.0):
                    for u in (int(tail[j]), int(head[j])):
                        if 0 < len(adj[u]) <= max_deg and u != 0:
                            frontier.add(u)
        visited = set(frontier)
        for _ in range(hops):
            nxt = set()
            for u in sorted(frontier, key=lambda x: len(adj[x])):
                for v, w in adj[u]:
                    if len(by_word[w]) <= 35:
                        free_w.add(w)
                    if v not in visited and 0 < len(adj[v]) <= max_deg and v != 0:
                        visited.add(v)
                        nxt.add(v)
                    if len(free_w) >= word_cap:
                        break
                if len(free_w) >= word_cap:
                    break
            frontier = nxt
            if len(free_w) >= word_cap:
                break

        free_w = {w for w in free_w if len(by_word[w]) <= 40 or w in pen_words or w in free_1}
        best_cur = S.best_arcs(cols, x_best, all_inc - free_w)
        pinned_cur = [j for f, w, j in best_cur if f >= 1 - 1e-6]
        assert len(pinned_cur) + len(free_w) == len(inc)

        # Since every even-length sentence has >= lb_even, any sentence strictly shorter
        # than min(obj_best, lb_even) must be odd!
        cutoff = obj_best - 1
        odd_only = False
        if lb_even is not None and cutoff <= lb_even:
            if cutoff % 2 == 0:
                cutoff -= 1
            if cutoff >= target_lb:
                odd_only = True

        print(f"  Round {it} ({mode}, d<={max_deg}, h={hops}): cur={obj_best:,} "
              f"(gap={obj_best - lp_obj:.2f}, {len(pen_words)} pen words), "
              f"free {len(free_w):,} words, cutoff={cutoff:,}{' (odd)' if odd_only else ''} "
              f"[{time.time() - t0:.0f}s]", flush=True)
        # Use cutoff instead of MIP start to avoid HiGHS 1.16's near-optimal start presolve bug!
        x_new, obj_new, _ = solve_pinned_mip(g, cols, cut_rows_gen, pinned_cur, free_w,
                                             time_limit=tlim, cutoff=cutoff, odd_only=odd_only,
                                             log=log_mip)
        if x_new is not None and obj_new < obj_best:
            x_best, obj_best = x_new, obj_new
            sched_idx = 0  # restart tight around the new smaller set of penalized words!
            print(f"  *** improved to {obj_best:,} letters! ***", flush=True)
        else:
            sched_idx += 1

    return x_best, obj_best


def main():
    ap = argparse.ArgumentParser(description="Find and certify the shortest complete palindrome using only HiGHS.")
    ap.add_argument("--dict", default="data/npdict.txt")
    ap.add_argument("--out-dir", default="out")
    ap.add_argument("--out", default="out/optimal_palindrome.txt")
    ap.add_argument("--heur-rounds", type=int, default=8)
    ap.add_argument("--mir-rounds", type=int, default=12)
    ap.add_argument("--resume-cert", action="store_true",
                    help="reuse saved out/cert_all.* and out/cert_even.* certificates")
    ap.add_argument("--log-mip", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    os.makedirs(args.out_dir, exist_ok=True)
    D = load(args.dict)
    g = Graph(D.keys())
    cols = L.build(g)

    # Phase 1: Dual certificates (all flows + even flows) in one HiGHS session
    cert_all_pkl = os.path.join(args.out_dir, "cert_all.pkl")
    cert_all_npz = os.path.join(args.out_dir, "cert_all_lp.npz")
    cert_even_pkl = os.path.join(args.out_dir, "cert_even.pkl")
    cert_even_npz = os.path.join(args.out_dir, "cert_even_lp.npz")
    if args.resume_cert and os.path.exists(cert_all_pkl) and os.path.exists(cert_even_pkl):
        with open(cert_all_pkl, "rb") as f:
            ca = pickle.load(f)
        da = np.load(cert_all_npz)
        x_first = da["x_first"] if "x_first" in da else da["x"]
        all_state = {
            "x_list": [x_first, da["x"]],
            "x_final": da["x"],
            "objective": float(da["objective"]),
            "row_dual": da["row_dual"],
            "col_dual": da["col_dual"],
            "parity_cuts": ca["parity_cuts"],
            "mir_cuts": ca["mir_cuts"],
        }
        print(f"Resumed certificates from {args.out_dir} (LP={all_state['objective']:,.4f}, "
              f"{len(ca['parity_cuts'])} parity + {len(ca['mir_cuts'])} MIR cuts)", flush=True)
    else:
        cert_all_pkl, cert_all_npz, cert_even_pkl, cert_even_npz, all_state = solve_dual_certificates(
            g, cols, args.out_dir, args.heur_rounds, args.mir_rounds, t0=t0
        )

    # Phase 2: Independent zero-trust exact-integer verification of both bounds
    print("\n=== Phase 2: Zero-trust exact-integer certificate verification ===", flush=True)
    lb_all, _ = V.verify(args.dict, cert_all_pkl, cert_all_npz)
    lb_even, _ = V.verify(args.dict, cert_even_pkl, cert_even_npz)
    # Any odd-length sentence has >= lb_all (rounded up to odd), any even has >= lb_even
    lb_odd = lb_all if lb_all % 2 == 1 else lb_all + 1
    certified_lb = min(lb_odd, lb_even)
    print(f"CERTIFIED LOWER BOUND: all >= {lb_all:,} (odd >= {lb_odd:,}), "
          f"even >= {lb_even:,} -> OVERALL >= {certified_lb:,} letters! [{time.time() - t0:.0f}s]",
          flush=True)

    # Phase 3: Find an optimal flow matching certified_lb
    x_best, obj_best = find_optimal_flow(g, cols, all_state, certified_lb, lb_even=lb_even,
                                         log_mip=args.log_mip, t0=t0)

    # Phase 4: Reconstruct and check the palindromic sentence
    print("\n=== Phase 4: Reconstruct & verify sentence ===", flush=True)
    x_conn = S.connect(g, cols, x_best, print)
    S.check_flow(g, cols, x_conn)
    keys = S.sentence(g, cols, S.euler(cols, x_conn))
    s = "".join(keys)
    assert s == s[::-1], "not a palindrome"
    assert {g.wid[k] for k in keys} == g.includable(), "missing includable phrase"
    assert len(s) == int((x_conn * cols["cost"]).sum())
    text = ", ".join(D[k] for k in keys)
    assert letters(text) == letters(text)[::-1] == s
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(text)

    status = "PROVABLY OPTIMAL!" if len(s) == certified_lb else f"gap {len(s) - certified_lb:,}"
    print(f"Wrote {args.out}: {len(keys):,} phrases, {len(set(keys)):,} distinct, {len(s):,} letters",
          flush=True)
    print(f"Certified lower bound: {certified_lb:,} | Built sentence: {len(s):,} -> {status} "
          f"(total {time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
