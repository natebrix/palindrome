"""Zero-trust exact-integer verifier for palindrome lower-bound certificates.

    python3 verify_proof.py proof/bound_814403.pkl.gz --sentence sentences/shortest_814403.txt
    python3 verify_proof.py out/cert_all.pkl out/cert_all_lp.npz

Uses NO LP or MIP solver (no highspy, no pyscipopt). Verifies from scratch:
1. Length parity on all 426,676 arcs: (len(word) - len(tail) - len(head)) is
   always even, so closing the 709 odd-leftover return arcs restricts precisely
   to even-length sentences.
2. Every parity cut (S, W): checks |W| is odd and independently builds the cut
   row directly from the graph by halving (sum_{w in W} cover_w +/- balance_S)
   and rounding up.
3. Every MIR cut: replays its exact integer aggregation and MIR rounding
   (r0 * q_j + min(r0, r_j) >= r0 * (q0 + 1)) in arbitrary-precision Python int
   arithmetic, verifying every multiplier sign and row index.
4. Each LP dual vector y: quantizes y to exact integers over Q = 10^6,
   computes A^T y exactly across all 427,579 columns, and proves the lower bound
   in exact Fraction arithmetic (with rigorous Neumaier-Shcherbina correction
   if any column ever had a negative reduced cost).
"""
import argparse
import gzip
import math
import pickle
import time
from fractions import Fraction

import numpy as np

from palgraph import Graph, letters, load


def build_columns(g):
    """Same column ordering as lp.build(g), without importing highspy."""
    co = g.coreachable()
    live = np.frombuffer(co, dtype=np.uint8).astype(bool)
    src = np.frombuffer(g.src, dtype=np.int32)
    dst = np.frombuffer(g.dst, dtype=np.int32)
    lab = np.frombuffer(g.lab, dtype=np.int32)
    keep = np.nonzero(live[dst])[0]
    wlen = np.array([len(w) for w in g.words], dtype=np.int64)
    acc = np.nonzero(np.array(g.accept, dtype=bool) & live)[0]
    acc = acc[acc != 0]
    nret = len(acc)
    return {
        "arc": np.concatenate([keep, -np.ones(nret, dtype=np.int64)]),
        "tail": np.concatenate([src[keep], acc]),
        "head": np.concatenate([dst[keep], np.zeros(nret, dtype=np.int64)]),
        "word": np.concatenate([lab[keep], -np.ones(nret, dtype=np.int64)]),
        "cost": np.concatenate([wlen[lab[keep]], np.zeros(nret, dtype=np.int64)]),
        "states": np.nonzero(live)[0],
        "includable": np.unique(lab[keep]),
    }


def _parity_row_from_scratch(cols, nnode, Sset, W, by_word, by_head, by_tail):
    """Independently derive the parity cut row from (S, W) by halving
    (cover(W) +/- flow_balance(S)) and rounding up, choosing the sparser side."""
    tail, head, word = cols["tail"], cols["head"], cols["word"]
    inS = np.zeros(nnode, dtype=bool)
    inS[list(Sset)] = True
    empty = np.zeros(0, dtype=np.int64)
    label = np.concatenate([by_word.get(w, empty) for w in W]) if W else empty
    W_arr = np.array(sorted(W), dtype=np.int64)
    best = None
    for into in (True, False):
        away = (inS[tail[label]] & ~inS[head[label]]) if into else (~inS[tail[label]] & inS[head[label]])
        keep = label[~away]
        side = by_head if into else by_tail
        cross = np.concatenate([side.get(u, empty) for u in Sset]) if Sset else empty
        far = tail[cross] if into else head[cross]
        cross = cross[~inS[far]]
        cross = cross[~np.isin(word[cross], W_arr)]
        idx = np.unique(np.concatenate([keep, cross]))
        if best is None or len(idx) < len(best):
            best = idx
    return best, (len(W) + 1) // 2


def _group(key):
    order = np.argsort(key, kind="stable")
    k = key[order]
    cut = np.nonzero(np.diff(k))[0] + 1
    return {int(key[s[0]]): s for s in np.split(order, cut) if len(s)}


def _load_pickle(path):
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rb") as f:
        return pickle.load(f)


def _check_dual(lp_rows, row_types, row_rhs, cost, is_ret, alive, y_in, Q=10**6):
    """Exact-integer dual feasibility check with rigorous Neumaier-Shcherbina error bound."""
    ncol = len(cost)
    assert len(y_in) == len(lp_rows), f"dual len {len(y_in)} != {len(lp_rows)} rows"
    y_int = [0] * len(lp_rows)
    dual_obj_num = 0
    is_int_y = np.issubdtype(np.asarray(y_in).dtype, np.integer)
    for r, (rt, rhs_r) in enumerate(zip(row_types, row_rhs)):
        yi = int(y_in[r]) if is_int_y else int(round(float(y_in[r]) * Q))
        if rt == "G" and yi < 0:
            yi = 0
        elif rt == "L" and yi > 0:
            yi = 0
        y_int[r] = yi
        dual_obj_num += yi * rhs_r

    aty = [0] * ncol
    for r, yi in enumerate(y_int):
        if yi == 0:
            continue
        cols_r, vals_r = lp_rows[r]
        for c, v in zip(cols_r, vals_r):
            aty[c] += yi * v

    delta_arc = Fraction(0)
    delta_ret = 0
    neg_arcs = neg_ret = 0
    for j in range(ncol):
        if not alive[j]:
            continue
        rc_j = Q * cost[j] - aty[j]
        if rc_j < 0:
            if is_ret[j]:
                neg_ret += 1
                if rc_j < delta_ret:
                    delta_ret = rc_j
            else:
                neg_arcs += 1
                ratio = Fraction(rc_j, cost[j])
                if ratio < delta_arc:
                    delta_arc = ratio

    exact_lb = Fraction(dual_obj_num + delta_ret, Fraction(Q) - delta_arc)
    return exact_lb, neg_arcs, neg_ret


def _replay_cuts(g, cols, parity_cuts, mir_cuts, cut_alive, log=print):
    """Independently build base rows, derive every parity cut, and replay every MIR cut."""
    ncol = len(cols["arc"])
    states, inc = cols["states"], cols["includable"]
    nstate, nword = len(states), len(inc)
    is_ret = cols["arc"] < 0

    row_of_state = [-1] * g.n
    for i, s in enumerate(states):
        row_of_state[int(s)] = i
    row_of_word = [-1] * len(g.words)
    for i, w in enumerate(inc):
        row_of_word[int(w)] = nstate + i
    ret_row = nstate + nword
    nrow_base = ret_row + 1
    rows_c = [[] for _ in range(nrow_base)]
    rows_v = [[] for _ in range(nrow_base)]
    for j in range(ncol):
        if not cut_alive[j]:
            continue
        st = row_of_state[int(cols["tail"][j])]
        sh = row_of_state[int(cols["head"][j])]
        if st != sh:
            rows_c[st].append(j); rows_v[st].append(-1)
            rows_c[sh].append(j); rows_v[sh].append(1)
        if is_ret[j]:
            rows_c[ret_row].append(j); rows_v[ret_row].append(1)
        else:
            rw = row_of_word[int(cols["word"][j])]
            rows_c[rw].append(j); rows_v[rw].append(1)
    lp_rows = [(rows_c[i], rows_v[i]) for i in range(nrow_base)]
    row_types = ["E"] * nstate + ["G"] * nword + ["L"]
    row_rhs = [0] * nstate + [1] * nword + [1]

    by_word = _group(cols["word"])
    by_head = _group(cols["head"])
    by_tail = _group(cols["tail"])
    for k, (Sset, W) in enumerate(parity_cuts):
        assert len(W) % 2 == 1, f"parity cut {k}: |W|={len(W)} is not odd"
        idx, rhs = _parity_row_from_scratch(cols, g.n, Sset, W, by_word, by_head, by_tail)
        live_idx = [int(c) for c in idx if cut_alive[int(c)]]
        lp_rows.append((live_idx, [1] * len(live_idx)))
        row_types.append("G")
        row_rhs.append(int(rhs))
    if log:
        log(f"[OK] Independently derived & checked {len(parity_cuts):,} parity cuts.")

    for k, (cc, cv, crhs, proof) in enumerate(mir_cuts):
        kind = proof[0]
        assert kind == "MIR", f"unknown cut kind {kind}"
        _, den, r0, num_mults = proof[:4]
        assert isinstance(den, int) and den > 0 and isinstance(r0, int) and 0 < r0 < den
        cur_nrow = len(lp_rows)
        agg = {}
        rhs_num = 0
        for r, nm in num_mults.items():
            assert isinstance(nm, int) and 0 <= r < cur_nrow
            rt = row_types[r]
            if rt == "G":
                assert nm >= 0, f"MIR cut {k}: negative multiplier on >= row {r}"
            elif rt == "L":
                assert nm <= 0, f"MIR cut {k}: positive multiplier on <= row {r}"
            rhs_num += nm * row_rhs[r]
            cols_r, vals_r = lp_rows[r]
            for c, v in zip(cols_r, vals_r):
                agg[c] = agg.get(c, 0) + nm * v
        q0, r0_chk = divmod(rhs_num, den)
        assert r0_chk == r0, f"MIR cut {k}: remainder mismatch {r0_chk} != {r0}"
        mir_rhs = r0 * (q0 + 1)
        raw_cols, raw_vals = [], []
        gg = mir_rhs
        for c, num in agg.items():
            qj, rj = divmod(num, den)
            iv = r0 * qj + (r0 if rj >= r0 else rj)
            if iv != 0:
                raw_cols.append(c)
                raw_vals.append(iv)
                gg = math.gcd(gg, abs(iv))
        if gg > 1:
            mir_rhs //= gg
            raw_vals = [v // gg for v in raw_vals]
        max_v = max(abs(v) for v in raw_vals)
        if max_v > 10000:
            S_div = max_v // 1000 + 1
            mir_rhs = mir_rhs // S_div
            nc, nv = [], []
            for c, v in zip(raw_cols, raw_vals):
                nv_i = -((-v) // S_div)
                if nv_i != 0:
                    nc.append(c); nv.append(nv_i)
            raw_cols, raw_vals = nc, nv
        assert mir_rhs == crhs, f"MIR cut {k}: RHS mismatch {mir_rhs} != {crhs}"
        assert dict(zip(raw_cols, raw_vals)) == dict(zip(cc, cv)), f"MIR cut {k}: coeff mismatch"
        lp_rows.append((raw_cols, raw_vals))
        row_types.append("G")
        row_rhs.append(int(mir_rhs))
    if log:
        log(f"[OK] Verified all {len(mir_cuts):,} MIR cuts in exact arbitrary-precision int arithmetic.")
    return lp_rows, row_types, row_rhs


def _even_alive(g, cols, log=print):
    """Verify the length-parity theorem on all arcs and return mask closing odd-leftover returns."""
    ncol = len(cols["arc"])
    is_ret = cols["arc"] < 0
    cost = [int(c) for c in cols["cost"]]
    tlen = [len(g.text[int(t)]) for t in cols["tail"]]
    hlen = [len(g.text[int(h)]) for h in cols["head"]]
    alive = [True] * ncol
    for j in range(ncol):
        if not is_ret[j]:
            assert (cost[j] - tlen[j] - hlen[j]) % 2 == 0, f"parity fails on arc {j}"
        elif tlen[j] % 2 == 1:
            alive[j] = False
    if log:
        log(f"[OK] Verified length parity on all {int((~is_ret).sum()):,} arcs; "
            f"closed {sum(not a for a in alive):,} odd-leftover returns.")
    return alive


def verify_combined(dict_path, cert_path, sentence_path=None, log=print):
    """Verify a combined certificate holding shared cuts plus both all-flow and even-flow duals."""
    t0 = time.time()
    D = load(dict_path)
    g = Graph(D.keys())
    cols = build_columns(g)
    ncol = len(cols["arc"])
    is_ret = cols["arc"] < 0
    cost = [int(c) for c in cols["cost"]]
    inc = cols["includable"]

    cert = _load_pickle(cert_path)
    Q = int(cert.get("Q", 10**6))
    alive_all = [True] * ncol
    alive_even = _even_alive(g, cols, log=log)
    lp_rows, row_types, row_rhs = _replay_cuts(
        g, cols, cert["parity_cuts"], cert["mir_cuts"], alive_all, log=log
    )

    ex_all, na, nr = _check_dual(lp_rows, row_types, row_rhs, cost, is_ret, alive_all, cert["y_all"], Q=Q)
    lb_all = math.ceil(ex_all)
    lb_odd = lb_all if lb_all % 2 == 1 else lb_all + 1
    if log:
        log(f"[CERTIFIED] All flows:  exact dual = {float(ex_all):,.6f} "
            f"(neg rc: {na} arcs, {nr} ret) -> all >= {lb_all:,} (odd >= {lb_odd:,})")

    ex_even, nae, nre = _check_dual(lp_rows, row_types, row_rhs, cost, is_ret, alive_even, cert["y_even"], Q=Q)
    c_even = math.ceil(ex_even)
    lb_even = c_even + (c_even % 2)
    if log:
        log(f"[CERTIFIED] Even flows: exact dual = {float(ex_even):,.6f} "
            f"(neg rc: {nae} arcs, {nre} ret) -> even >= {lb_even:,}")

    overall = min(lb_odd, lb_even)
    if log:
        log(f"[CERTIFIED] OVERALL LOWER BOUND = {overall:,} letters [{time.time() - t0:.1f}s]")

    if sentence_path:
        text = open(sentence_path, encoding="utf-8").read().strip()
        s = letters(text)
        assert s == s[::-1], "not a palindrome"
        keys = [letters(p) for p in text.split(", ")]
        assert {g.wid[k] for k in keys} == set(int(w) for w in inc), "missing includable phrase"
        if log:
            verdict = "PROVABLY OPTIMAL!" if len(s) == overall else f"gap {len(s) - overall:,}"
            log(f"[CHECK] {sentence_path}: {len(keys):,} phrases, {len(s):,} letters, "
                f"distinct={len(set(keys)):,}/{len(inc):,} -> {verdict}")
    return overall, (ex_all, ex_even)


def verify(dict_path, cert_pkl, lp_npz, sentence_path=None, log=print):
    """Verify a single-model certificate pair (cert.pkl, lp.npz)."""
    t0 = time.time()
    D = load(dict_path)
    g = Graph(D.keys())
    cols = build_columns(g)
    ncol = len(cols["arc"])
    is_ret = cols["arc"] < 0
    cost = [int(c) for c in cols["cost"]]
    inc = cols["includable"]

    cert = _load_pickle(cert_pkl)
    even = bool(cert["even"])
    derived_before_even = bool(cert.get("derived_before_even", False))

    alive = _even_alive(g, cols, log=log) if even else [True] * ncol
    cut_alive = [True] * ncol if derived_before_even else alive
    lp_rows, row_types, row_rhs = _replay_cuts(
        g, cols, cert["parity_cuts"], cert["mir_cuts"], cut_alive, log=log
    )

    d = np.load(lp_npz)
    exact_lb, neg_arcs, neg_ret = _check_dual(
        lp_rows, row_types, row_rhs, cost, is_ret, alive, d["row_dual"]
    )
    ceil_lb = math.ceil(exact_lb)
    eff_lb = ceil_lb + (ceil_lb % 2) if even else ceil_lb
    kind_str = "even-length sentences" if even else "all sentences"
    if log:
        log(f"[CERTIFIED] Exact dual = {float(exact_lb):,.6f} "
            f"(neg rc: {neg_arcs} arcs, {neg_ret} ret) -> {kind_str} >= {eff_lb:,} letters "
            f"[{time.time() - t0:.1f}s]")

    if sentence_path and not even:
        text = open(sentence_path, encoding="utf-8").read().strip()
        s = letters(text)
        assert s == s[::-1], "not a palindrome"
        keys = [letters(p) for p in text.split(", ")]
        assert {g.wid[k] for k in keys} == set(int(w) for w in inc), "missing includable phrase"
        if log:
            log(f"[CHECK] Sentence {sentence_path}: {len(keys):,} phrases, {len(s):,} letters, "
                f"palindrome=True, distinct={len(set(keys)):,}/{len(inc):,}")

    return eff_lb, exact_lb


def main():
    ap = argparse.ArgumentParser(description="Zero-trust exact-integer verifier for palindrome lower bounds.")
    ap.add_argument("cert_pkl", help="combined certificate (.pkl.gz) or single-model cert (.pkl)")
    ap.add_argument("lp_npz", nargs="?", default=None, help="LP dual .npz (only for single-model cert)")
    ap.add_argument("--dict", default="data/npdict.txt")
    ap.add_argument("--sentence", default=None)
    args = ap.parse_args()
    if args.lp_npz is None:
        verify_combined(args.dict, args.cert_pkl, args.sentence)
    else:
        verify(args.dict, args.cert_pkl, args.lp_npz, args.sentence)


if __name__ == "__main__":
    main()
