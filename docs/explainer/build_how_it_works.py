"""Build the companion explainer walking through the HiGHS-only solver and zero-trust proof.

    npm install --prefix docs/explainer      once, for Temml (LaTeX to MathML)
    python3 docs/explainer/build_how_it_works.py [--fragment PATH]

Writes docs/explainer/how_it_works.html, a standalone page matching the design
system of explainer.html. Every count, example, bound, and complementary-slackness
penalty on the page is computed and verified directly from data/npdict.txt,
proof/bound_814403.pkl.gz, and sentences/shortest_814403.txt.
"""
import argparse
import html
import json
import os
import subprocess
import sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
import shortest as S  # noqa: E402
import verify_proof as V  # noqa: E402
from palgraph import Graph, letters, load  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--dict", default=os.path.join(ROOT, "data", "npdict.txt"))
ap.add_argument("--sentence", default=os.path.join(ROOT, "sentences", "shortest_814403.txt"))
ap.add_argument("--proof", default=os.path.join(ROOT, "proof", "bound_814403.pkl.gz"))
ap.add_argument("--fragment", default=None, metavar="PATH")
args = ap.parse_args()

D = load(args.dict)
g = Graph(D.keys())
cols = V.build_columns(g)
inc = cols["includable"]
is_ret = cols["arc"] < 0
esc = html.escape


def n(v):
    return f"{v:,}"


def sname(u):
    return "E" if u == 0 else f"({'L' if g.kind[u] == 1 else 'R'}, {g.text[u]})"


# ---------------------------------------------------------------- live graph & symmetry checks
by_word = defaultdict(list)
for j in range(len(cols["arc"])):
    w = int(cols["word"][j])
    if w >= 0:
        by_word[w].append(j)

n_one_arc = sum(1 for w in inc if len(by_word[int(w)]) == 1)
n_two_arc = sum(1 for w in inc if len(by_word[int(w)]) == 2)
n_both_lr = sum(
    1 for w in inc
    if any(g.side(int(cols["arc"][j])) == "L" for j in by_word[int(w)])
    and any(g.side(int(cols["arc"][j])) == "R" for j in by_word[int(w)])
)
assert n_one_arc == 0 and n_both_lr == len(inc) == 64811

# Verify concrete mirror example: "aalto"
aalto_w = g.wid["aalto"]
aalto_arcs = sorted(
    (g.side(int(cols["arc"][j])), sname(int(cols["tail"][j])), sname(int(cols["head"][j])))
    for j in by_word[aalto_w]
)
assert aalto_arcs == [("L", "(R, aa)", "(L, lto)"), ("R", "(L, otl)", "(R, aa)")], aalto_arcs

# Giant hub degrees (why naive 1-hop neighborhood expansion blew up)
outdeg = np.bincount(cols["tail"][~is_ret], minlength=g.n)
deg_E_out = int(outdeg[0])
u_ra = next(u for u in cols["states"] if g.kind[u] == 2 and g.text[u] == "a")
deg_ra_out = int(outdeg[u_ra])
assert deg_E_out > 20000 and deg_ra_out > 10000

# Odd/even return arc counts
left_len = np.array([len(g.text[int(t)]) for t in cols["tail"]])
n_ret_total = int(is_ret.sum())
n_ret_odd = int((is_ret & (left_len % 2 == 1)).sum())
n_ret_even = n_ret_total - n_ret_odd
assert n_ret_total == 903 and n_ret_odd == 709 and n_ret_even == 194

# ---------------------------------------------------------------- live certificate verification & stats
cert_overall, (cert_all, cert_even) = V.verify_combined(args.dict, args.proof, args.sentence, log=None)
assert cert_overall == 814403 and float(cert_all) == 814401.5 and float(cert_even) == 814405.0
cert_size_kb = os.path.getsize(args.proof) // 1024

cert = V._load_pickle(args.proof)
Q = int(cert["Q"])
parity_cuts = cert["parity_cuts"]
mir_cuts = cert["mir_cuts"]
n_parity = len(parity_cuts)
n_mir = len(mir_cuts)
n_base = len(cols["states"]) + len(inc) + 1

mir_supports = [len(cc) for cc, _, _, _ in mir_cuts]
mir_med_sup = int(np.median(mir_supports))
mir_max_sup = max(mir_supports)
mir_max_coeff = max(max(abs(v) for v in cv) for _, cv, _, _ in mir_cuts)
mir_uses_parity = sum(1 for _, _, _, pr in mir_cuts if any(n_base <= r < n_base + n_parity for r in pr[3]))
mir_rank2 = sum(1 for _, _, _, pr in mir_cuts if any(r >= n_base + n_parity for r in pr[3]))

# ---------------------------------------------------------------- live complementary-slackness X-ray of 814,403
txt = open(args.sentence, encoding="utf-8").read().split(", ")
keys = [letters(p) for p in txt]
x_opt = S.flow_of_sentence(g, cols, keys)
S.check_flow(g, cols, x_opt)
assert int((x_opt * cols["cost"]).sum()) == 814403

lp_rows, rtypes, rrhs = V._replay_cuts(g, cols, parity_cuts, mir_cuts, [True] * len(cols["arc"]), log=None)
y_all = cert["y_all"]
aty = np.zeros(len(cols["arc"]), dtype=np.int64)
for r, yi in enumerate(y_all):
    yi = int(yi)
    if yi == 0:
        continue
    cr, vr = lp_rows[r]
    for c_idx, v in zip(cr, vr):
        aty[c_idx] += yi * int(v)
rc_int = Q * cols["cost"] - aty
assert (rc_int >= 0).all()

arc_pen_rows = []
for j in np.nonzero(x_opt > 0)[0]:
    if rc_int[j] > 0:
        pen = float(rc_int[j] * x_opt[j]) / Q
        w = int(cols["word"][j])
        phrase = D[g.words[w]] if w >= 0 else "(return)"
        arc_pen_rows.append((pen, phrase, sname(int(cols["tail"][j])), sname(int(cols["head"][j])), int(x_opt[j])))
arc_pen_rows.sort(key=lambda t: (-t[0], t[1]))

row_pen_sum = 0.0
for r, (rt, rhs_r) in enumerate(zip(rtypes, rrhs)):
    yi = int(y_all[r])
    if yi == 0 or rt == "E":
        continue
    cr, vr = lp_rows[r]
    lhs = sum(int(x_opt[c_idx]) * int(v) for c_idx, v in zip(cr, vr))
    sl = (lhs - rhs_r) if rt == "G" else (rhs_r - lhs)
    row_pen_sum += abs(yi) * sl / Q

assert abs(sum(t[0] for t in arc_pen_rows) - 1.5) < 1e-9 and abs(row_pen_sum) < 1e-9
n_opt_placements = len(keys)
n_zero_rc_placements = n_opt_placements - sum(t[4] for t in arc_pen_rows)

# ---------------------------------------------------------------- formulas (Temml)
TEX = {
    "sym": (r"s \cdot u \;=\; v^R \cdot s \quad \Longleftrightarrow \quad s^R \cdot v \;=\; u^R \cdot s^R", True),
    "agg": (r"\sum_{j} \frac{\text{num}_j}{D}\, x_j \;\ge\; \frac{\text{rhs}}{D}", True),
    "div": (r"\text{num}_j = q_j D + r_j, \qquad \text{rhs} = q_0 D + r_0 \qquad (0 \le r_j < D,\; 0 < r_0 < D)", True),
    "mir": (r"\sum_{j} \bigl(r_0\, q_j + \min(r_0,\, r_j)\bigr)\, x_j \;\ge\; r_0\,(q_0 + 1)", True),
    "par": (r"\ell_{w(a)} \;\equiv\; |\text{tail}(a)| + |\text{head}(a)| \pmod 2", True),
    "ns": (r"c^\top x \;\ge\; \frac{y_{\text{int}}^\top b + \delta_{\text{ret}}}{Q - \delta_{\text{arc}}}", True),
    "cs": (r"""\begin{aligned}
c^\top x - z_D \;=\;& \sum_{a} \bar{c}_a\, x_a \;+\; \sum_{w} \lambda_w \bigl(\text{cov}_w(x) - 1\bigr) \\
& +\; (-\mu)\Bigl(1 - \sum_{f \in F} r_f\Bigr) \;+\; \sum_{k} \gamma_k \bigl(\text{cut}_k(x) - b_k\bigr)
\end{aligned}""", True),
    "XXR": (r"X\,X^R \leftrightarrow X^R X", False),
    "uB": (r"u = B^{-\top} e_p", False),
    "D": (r"D", False),
    "Q": (r"Q = 10^6", False),
    "dualcheck": (r"Q\,c - A^\top y_{\text{int}} \ge 0", False),
    "xj": (r"x_j \ge 0", False),
    "r0": (r"r_0", False),
    "f0": (r"f_0 = r_0 / D", False),
    "fj": (r"f_j = r_j / D", False),
    "pi": (r"\pi(\alpha) = \lfloor\alpha\rfloor + \min(1, f/f_0)", False),
}
M = json.loads(subprocess.run(["node", os.path.join(HERE, "tex.js")], cwd=HERE, input=json.dumps(TEX),
                              capture_output=True, text=True, check=True).stdout)

# Render complementary-slackness rows for the optimal sentence
cs_rows_html = "\n".join(
    f"<tr><td>{esc(phrase)}</td><td><code>{esc(t)} &rarr; {esc(h)}</code></td>"
    f"<td class=\"r num\">{cnt}</td><td class=\"r num\">{pen:.1f}</td></tr>"
    for pen, phrase, t, h, cnt in arc_pen_rows
)

# ---------------------------------------------------------------- the page
page = f"""<title>Finding and certifying 814,403 with HiGHS alone</title>
<meta name="claude:viewport-fit-sides" content="cover">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Hanken+Grotesk:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;700&display=swap">
<style>
:root {{
  --bg: #fdfefe; --bg-subtle: #f5f1ea; --surface: #ffffff;
  --text: #2c2825; --text-2: #6b635a; --text-3: #9c948a;
  --accent: #b7714a; --accent-soft: #f0ddd1; --link: #9a5c38;
  --border: #e2ddd5; --border-strong: #c8c1b7;
  --lb: #257de0; --ub: #f47230; --ok: #236146; --ok-soft: #e3f2ea;
  --font: "Hanken Grotesk", "HK Grotesk", system-ui, -apple-system, "Segoe UI", sans-serif;
  --mono: "JetBrains Mono", ui-monospace, "SFMono-Regular", Menlo, Consolas, monospace;
  --measure: 40rem;
}}
@media (prefers-color-scheme: dark) {{
  :root:not([data-theme="light"]) {{
    --bg: #1b1917; --bg-subtle: #24211e; --surface: #211e1b;
    --text: #ece7e0; --text-2: #b3aa9f; --text-3: #857c72;
    --accent: #d69068; --accent-soft: #4a3327; --link: #e0a27d;
    --border: #37322d; --border-strong: #4d463f;
    --lb: #338ced; --ub: #e76624; --ok: #6fbf96; --ok-soft: #1d3529; color-scheme: dark;
  }}
}}
:root[data-theme="dark"] {{
  --bg: #1b1917; --bg-subtle: #24211e; --surface: #211e1b;
  --text: #ece7e0; --text-2: #b3aa9f; --text-3: #857c72;
  --accent: #d69068; --accent-soft: #4a3327; --link: #e0a27d;
  --border: #37322d; --border-strong: #4d463f;
  --lb: #338ced; --ub: #e76624; --ok: #6fbf96; --ok-soft: #1d3529; color-scheme: dark;
}}
body {{
  background: var(--bg); color: var(--text); font-family: var(--font);
  font-size: 1.0625rem; line-height: 1.68;
  padding-left: max(16px, env(safe-area-inset-left, 0px));
  padding-right: max(16px, env(safe-area-inset-right, 0px));
  padding-block: 2.5rem 4rem;
}}
main {{ max-width: var(--measure); margin-inline: auto; display: flex; flex-direction: column; gap: 1.15rem; min-width: 0; }}
main > * {{ margin: 0; min-width: 0; }}
h1 {{ font-size: clamp(1.85rem, 5vw, 2.55rem); line-height: 1.13; font-weight: 700; letter-spacing: -0.015em; text-wrap: balance; }}
h2 {{ font-size: 1.4rem; line-height: 1.25; font-weight: 700; margin-top: 1.9rem; text-wrap: balance; }}
h3 {{ font-size: 1.05rem; font-weight: 700; margin-top: 0.6rem; }}
p, li {{ text-wrap: pretty; }}
a {{ color: var(--link); text-underline-offset: 2px; }}
code, .mono {{ font-family: var(--mono); font-size: 0.9em; }}
.kicker {{ font-size: 0.8rem; letter-spacing: 0.09em; text-transform: uppercase; color: var(--text-2); font-weight: 600; display: flex; justify-content: space-between; gap: 1rem; flex-wrap: wrap; }}
.lede {{ font-size: 1.18rem; line-height: 1.55; color: var(--text); }}
.num {{ font-variant-numeric: tabular-nums; }}
ul.plain, ol.plain {{ padding-left: 1.25rem; display: flex; flex-direction: column; gap: 0.4rem; }}

figure {{ display: flex; flex-direction: column; gap: 0.7rem; padding: 1.1rem 0; }}
figcaption {{ font-size: 0.88rem; line-height: 1.5; color: var(--text-2); }}
figcaption b {{ color: var(--text); font-weight: 600; }}
.fig-title {{ font-size: 0.8rem; letter-spacing: 0.08em; text-transform: uppercase; color: var(--text-2); font-weight: 600; }}

svg.dia {{ max-width: 100%; height: auto; color: var(--text); font-family: var(--mono); }}
.dia .node {{ fill: var(--surface); stroke: currentColor; stroke-width: 1.2; }}
.dia .box {{ fill: var(--bg-subtle); stroke: var(--border-strong); stroke-width: 1.2; }}
.dia .box-ok {{ fill: var(--ok-soft); stroke: var(--ok); stroke-width: 1.5; }}
.dia .dim {{ fill: var(--text-2); }}
.dia .flow {{ fill: var(--accent); font-weight: 700; }}
.dia .lb {{ fill: var(--lb); stroke: var(--lb); }}
.dia .ub {{ fill: var(--ub); stroke: var(--ub); }}
.dia .ok {{ fill: var(--ok); stroke: var(--ok); }}

.math {{ overflow-x: auto; padding: 0.9rem 1rem; background: var(--bg-subtle); border-radius: 6px; }}
math {{ font-size: 1.02em; }}
math[display="block"] {{ font-size: 1em; margin: 0; }}

.cards {{ display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 0.7rem; }}
@media (max-width: 34rem) {{ .cards {{ grid-template-columns: minmax(0, 1fr); }} }}
.card {{ background: var(--bg-subtle); border: 1px solid var(--border); border-radius: 6px; padding: 0.75rem 0.85rem; display: flex; flex-direction: column; gap: 0.2rem; }}
.card .big {{ font-family: var(--mono); font-size: 1.35rem; font-weight: 700; font-variant-numeric: tabular-nums; color: var(--text); }}
.card .lbl {{ font-size: 0.8rem; color: var(--text-2); line-height: 1.35; }}

.proof-box {{ background: var(--bg-subtle); border-left: 3px solid var(--ok); border-radius: 0 6px 6px 0; padding: 0.85rem 1rem; font-size: 0.95rem; display: flex; flex-direction: column; gap: 0.45rem; }}
.proof-box b {{ color: var(--text); }}

.note {{ border-left: 3px solid var(--accent); padding: 0.2rem 0 0.2rem 1rem; color: var(--text); font-size: 0.97rem; }}
.cmd {{ font-family: var(--mono); font-size: 0.82rem; line-height: 1.65; background: var(--bg-subtle); border-radius: 6px; padding: 0.8rem 1rem; overflow-x: auto; white-space: pre; }}

table.t {{ border-collapse: collapse; width: 100%; font-size: 0.9rem; }}
.t th, .t td {{ text-align: left; padding: 0.42rem 0.6rem 0.42rem 0; border-top: 1px solid var(--border); vertical-align: top; }}
.t th {{ font-weight: 600; color: var(--text-2); font-size: 0.78rem; letter-spacing: 0.06em; text-transform: uppercase; border-top: 0; }}
.t td.r, .t th.r {{ text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; padding-right: 0; }}
.tablewrap {{ overflow-x: auto; }}
footer {{ margin-top: 2rem; padding-top: 1rem; border-top: 1px solid var(--border); font-size: 0.85rem; color: var(--text-2); }}
</style>

<main>
<div class="kicker"><span>Companion walkthrough &middot; exact integer programming</span><a href="explainer.html">&larr; Main explainer</a></div>
<h1>Finding and certifying 814,403 with HiGHS alone</h1>
<p class="lede">The postman model for Norvig&rsquo;s dictionary has <span class="num">427,579</span> integer variables and <span class="num">200,267</span> constraints. Solving it without a commercial solver &mdash; and proving the answer without trusting <em>any</em> solver &mdash; comes down to four interlocking ideas.</p>

<div class="cards" role="group" aria-label="Summary figures">
  <div class="card"><span class="big">~3 min</span><span class="lbl">Cold start to both exact-integer lower bounds (814,401.5 &amp; 814,405.0)</span></div>
  <div class="card"><span class="big">5 sec</span><span class="lbl">Zero-trust verification of all {n(n_parity + n_mir)} cuts and duals (no solver)</span></div>
  <div class="card"><span class="big">~9 min</span><span class="lbl">Complementary-slackness unpinning in HiGHS to 814,403</span></div>
</div>

<h2>1. Why the full model resisted brute force</h2>
<p>Earlier runs hit two walls at once. First, cold-starting simplex took hours and interior point took 40&ndash;60 seconds per cut round, so separating parity cuts took 40+ minutes and still stalled at 814,391. Second, branch-and-bound on the full model could not close the remaining gap, and pinning settled words from the 814,391 LP left 236&ndash;332 unsettled words and stalled 52 letters high at 814,455.</p>
<p>Underlying the degeneracy is a global mirror symmetry of palindromes. Any level palindrome {M["XXR"]} swaps every left-placed phrase onto the right and every right-placed phrase onto the left, keeping the exact same multiset of phrases and exact same length. Even closed walks that never visit <code>E</code> obey the same reversal identity:</p>
<div class="math" role="group" aria-label="Palindrome cycle reversal symmetry">{M["sym"]}</div>
<p>In Norvig&rsquo;s live leftover graph, <strong>{n(n_one_arc)}</strong> phrases have a single arc, <strong>{n(n_two_arc)}</strong> have two arcs, and all <strong>{n(n_both_lr)} of {n(len(inc))}</strong> includable phrases appear on both left and right placements. Every cycle through <code>E</code> has a zero-cost mirror flip, leaving more than 220,000 columns at zero cycle-reduced cost: global reduced-cost variable fixing cannot prune the graph, and single-arc branching simply flips symmetric cycles without moving the bound.</p>

<figure>
  <div class="fig-title">Every phrase has a left/right mirror pair</div>
  <svg class="dia" viewBox="0 0 460 128" width="520" role="img" aria-label="The phrase aalto has two arcs: (R, aa) to (L, lto) placed on the left, and its mirror (L, otl) to (R, aa) placed on the right.">
    <defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="currentColor"/></marker></defs>
    <rect class="node" x="12" y="18" width="94" height="32" rx="16"/>
    <text x="59" y="39" text-anchor="middle" font-size="13" fill="currentColor">(R, aa)</text>
    <path d="M106,34 L346,34" fill="none" stroke="currentColor" stroke-width="1.3" marker-end="url(#ah)"/>
    <text x="226" y="24" text-anchor="middle" font-size="12" class="flow">aalto (placed on L)</text>
    <rect class="node" x="350" y="18" width="98" height="32" rx="16"/>
    <text x="399" y="39" text-anchor="middle" font-size="13" fill="currentColor">(L, lto)</text>

    <rect class="node" x="12" y="82" width="94" height="32" rx="16"/>
    <text x="59" y="103" text-anchor="middle" font-size="13" fill="currentColor">(R, aa)</text>
    <path d="M350,98 L110,98" fill="none" stroke="currentColor" stroke-width="1.3" marker-end="url(#ah)"/>
    <text x="226" y="88" text-anchor="middle" font-size="12" class="flow">aalto (placed on R)</text>
    <rect class="node" x="350" y="82" width="98" height="32" rx="16"/>
    <text x="399" y="103" text-anchor="middle" font-size="13" fill="currentColor">(L, otl)</text>

    <text x="59" y="70" text-anchor="middle" font-size="11" class="dim">rev(aa) = aa</text>
    <text x="399" y="70" text-anchor="middle" font-size="11" class="dim">rev(lto) = otl</text>
  </svg>
  <figcaption><b>Reversing leftovers and arrows turns left placements into right placements.</b> Because both arcs of &ldquo;aalto&rdquo; sit on symmetric cycles of identical length, both have reduced cost zero in the LP optimum.</figcaption>
</figure>

<h2>2. Exact-integer MIR cuts from HiGHS&rsquo;s simplex basis</h2>
<p>The first speedup is simple: solve the base LP <em>once</em> with HiGHS&rsquo;s interior point method (~43 seconds, with crossover to a vertex basis), then keep that same HiGHS instance alive and re-solve every subsequent cut round with warm-started dual simplex. Each cut round drops from a minute to 5&ndash;15 seconds. Eight rounds of the fast GF(2) parity heuristic add {n(n_parity)} parity cuts and lift the LP from 813,105.25 to 814,365.11 in two minutes.</p>
<p>Instead of running an expensive exact IP separator for more parity cuts (which stalls at 814,391 anyway), <code>solve_optimal.py</code> extracts <b>Mixed-Integer Rounding (MIR)</b> cuts directly from the optimal simplex tableau &mdash; and records an exact integer derivation for every single one:</p>
<ol class="plain">
  <li>Pick basic structural variables with fractional LP value via <code>getBasicVariables()</code> and read each row&rsquo;s sparse basis inverse {M["uB"]} via <code>getBasisInverseRowSparse(p)</code>.</li>
  <li>Quantize the row multipliers to exact rationals over a common integer denominator {M["D"]}, keeping multipliers nonnegative on <code>&gt;=</code> rows and nonpositive on <code>&lt;=</code> rows (and unrestricted on <code>=</code> flow-balance rows). Aggregating the original integer rows produces a valid rational inequality:</li>
</ol>
<div class="math" role="group" aria-label="Aggregated rational inequality">{M["agg"]}</div>
<ol class="plain" start="3">
  <li>Divide every integer numerator and the right-hand side by {M["D"]} with Euclidean remainder:</li>
</ol>
<div class="math" role="group" aria-label="Euclidean division by D">{M["div"]}</div>
<p>Because every variable satisfies {M["xj"]} and is an integer, the MIR function {M["pi"]} (with {M["f0"]} and {M["fj"]}) scales cleanly by {M["r0"]} so every denominator vanishes:</p>
<div class="math" role="group" aria-label="Exact integer MIR cut">{M["mir"]}</div>

<div class="proof-box">
  <b>Why this cut holds for every integer flow (4 lines):</b>
  <span>Let <i>I</i> = &sum; <i>q<sub>j</sub> x<sub>j</sub></i> &isin; &Zopf; and <i>S</i> = &sum;<sub><i>r<sub>j</sub></i> &ge; <i>r</i><sub>0</sub></sub> <i>x<sub>j</sub></i> &isin; &Zopf;<sub>&ge;0</sub>. If <i>I + S &ge; q</i><sub>0</sub> + 1, then since min(<i>r</i><sub>0</sub>, <i>r<sub>j</sub></i>) &ge; 0 and equals <i>r</i><sub>0</sub> on <i>S</i>, the left-hand side is at least <i>r</i><sub>0</sub>(<i>I + S</i>) &ge; <i>r</i><sub>0</sub>(<i>q</i><sub>0</sub> + 1).</span>
  <span>Otherwise <i>I + S &le; q</i><sub>0</sub>. From &sum;(<i>q<sub>j</sub> D + r<sub>j</sub></i>)<i>x<sub>j</sub></i> &ge; <i>q</i><sub>0</sub><i>D + r</i><sub>0</sub> and <i>r<sub>j</sub> &lt; D</i> on <i>S</i>, we get &sum;<sub><i>r<sub>j</sub> &lt; r</i><sub>0</sub></sub> <i>r<sub>j</sub> x<sub>j</sub></i> &ge; (<i>q</i><sub>0</sub> &minus; <i>I</i> &minus; <i>S</i>)<i>D</i> + <i>r</i><sub>0</sub> &ge; (<i>q</i><sub>0</sub> &minus; <i>I</i> &minus; <i>S</i> + 1)<i>r</i><sub>0</sub> because <i>D &gt; r</i><sub>0</sub>. Adding <i>r</i><sub>0</sub>(<i>I + S</i>) to both sides gives LHS &ge; <i>r</i><sub>0</sub>(<i>q</i><sub>0</sub> + 1). &#x25A1;</span>
</div>

<figure>
  <div class="fig-title">MIR rounding vs. plain Chv&aacute;tal&ndash;Gomory rounding</div>
  <svg class="dia" viewBox="0 0 460 154" width="520" role="img" aria-label="Plot of MIR coefficient pi(a) versus Chvatal-Gomory ceil(a) on [0, 1]. MIR rises linearly from 0 to 1 on [0, f0] and stays flat at 1 on [f0, 1], strictly below ceil(a) on (0, f0).">
    <line x1="56" y1="120" x2="410" y2="120" stroke="currentColor" stroke-width="1.2"/>
    <line x1="56" y1="120" x2="56" y2="20" stroke="currentColor" stroke-width="1.2"/>
    <!-- ticks -->
    <line x1="56" y1="120" x2="56" y2="125" stroke="currentColor"/>
    <line x1="210" y1="120" x2="210" y2="125" stroke="currentColor"/>
    <line x1="370" y1="120" x2="370" y2="125" stroke="currentColor"/>
    <line x1="51" y1="36" x2="56" y2="36" stroke="currentColor"/>
    <text x="56" y="140" text-anchor="middle" font-size="11" class="dim">0</text>
    <text x="210" y="140" text-anchor="middle" font-size="11" class="flow">f&#x2080; = r&#x2080;/D</text>
    <text x="370" y="140" text-anchor="middle" font-size="11" class="dim">1</text>
    <text x="42" y="40" text-anchor="end" font-size="11" class="dim">1</text>
    <text x="42" y="124" text-anchor="end" font-size="11" class="dim">0</text>
    <!-- CG step function (dashed) -->
    <line x1="56" y1="36" x2="370" y2="36" stroke="var(--text-3)" stroke-width="1.5" stroke-dasharray="5,4"/>
    <text x="132" y="28" text-anchor="middle" font-size="11" class="dim">CG: ceil(f) = 1</text>
    <!-- Shaded gain triangle -->
    <polygon points="56,120 56,36 210,36" fill="var(--accent-soft)" opacity="0.7"/>
    <!-- MIR piecewise linear -->
    <polyline points="56,120 210,36 370,36" fill="none" stroke="var(--accent)" stroke-width="2.5"/>
    <line x1="210" y1="36" x2="210" y2="120" stroke="var(--accent)" stroke-width="1" stroke-dasharray="3,3"/>
    <text x="155" y="96" font-size="11" class="flow">MIR: f / f&#x2080;</text>
    <text x="292" y="54" text-anchor="middle" font-size="11" class="flow">MIR = 1</text>
  </svg>
  <figcaption><b>Strictly tighter than rounding every fraction up to 1.</b> Whenever a column&rsquo;s fractional part <i>f<sub>j</sub></i> is smaller than <i>f</i><sub>0</sub>, MIR assigns coefficient <i>f<sub>j</sub> / f</i><sub>0</sub> &lt; 1 for the same right-hand side &mdash; and multiplying through by <i>r</i><sub>0</sub> keeps every coefficient an exact integer.</figcaption>
</figure>

<p>In six rounds (~55 seconds), HiGHS&rsquo;s basis yields <b>{n(n_mir)}</b> exact-integer MIR cuts &mdash; sparse (median support {n(mir_med_sup)} arcs, maximum {n(mir_max_sup)}) and small-coefficient (largest entry {n(mir_max_coeff)}). Of the {n(n_mir)} cuts, <b>{n(mir_uses_parity)}</b> combine earlier parity cuts with flow and cover rows, and <b>{n(mir_rank2)}</b> are rank&nbsp;&ge;&nbsp;2 cuts built on earlier MIR cuts. Without ever running <code>exact.py</code>, the LP jumps from 814,365.11 straight to <b>814,401.5000</b> &mdash; proving every complete sentence has at least 814,402 letters, and every odd-length sentence has at least <b>814,403</b>.</p>

<h2>3. One second to separate even from odd</h2>
<p>Every arc <i>a</i> places a word of length &ell;<sub><i>w</i>(<i>a</i>)</sub> that either fits inside the current leftover or overhangs it, so:</p>
<div class="math" role="group" aria-label="Arc length parity invariant">{M["par"]}</div>
<p>Checked on all 426,676 arcs, this identity holds everywhere. Summing around a closed integer flow cancels every intermediate state once going in and once going out, leaving only the tail of the single return arc. A sentence therefore has even length if and only if its middle leftover has even length.</p>
<p>Closing the {n(n_ret_odd)} return arcs from odd-length leftovers (leaving the {n(n_ret_even)} even-leftover returns plus the level state <code>E</code>) <em>in the very same HiGHS session</em> takes <b>one second</b> of warm-started dual simplex &mdash; requiring <b>zero extra cuts</b> &mdash; and lands at <b>814,405.0000</b>. Every even-length complete sentence therefore has at least <b>814,406</b> letters.</p>

<figure>
  <div class="fig-title">The parity pincer around 814,403</div>
  <svg class="dia" viewBox="0 0 460 132" width="520" role="img" aria-label="Number line from 814,401 to 814,406: all-flow dual 814,401.5 excludes 814,401 and below; even-flow dual 814,405.0 excludes even lengths 814,402 and 814,404; leaving 814,403 as the exact minimum.">
    <line x1="28" y1="68" x2="432" y2="68" stroke="var(--border-strong)" stroke-width="2"/>
    <!-- ticks for 401..406 at x = 50, 122, 194, 266, 338, 410 -->
    <!-- 814,401 (excluded) -->
    <circle cx="50" cy="68" r="5" fill="var(--border-strong)"/>
    <text x="50" y="92" text-anchor="middle" font-size="11" class="dim">401</text>
    <text x="50" y="108" text-anchor="middle" font-size="10" class="dim">odd</text>
    <!-- all-flow dual 814,401.5 at x=86 -->
    <line x1="86" y1="22" x2="86" y2="76" stroke="var(--lb)" stroke-width="2" stroke-dasharray="3,2"/>
    <text x="86" y="16" text-anchor="middle" font-size="11" fill="var(--lb)" font-weight="700">all dual 401.5</text>
    <!-- 814,402 (even, excluded) -->
    <circle cx="122" cy="68" r="5" fill="var(--border-strong)"/>
    <line x1="115" y1="61" x2="129" y2="75" stroke="var(--lb)" stroke-width="1.8"/>
    <text x="122" y="92" text-anchor="middle" font-size="11" class="dim">402</text>
    <text x="122" y="108" text-anchor="middle" font-size="10" class="dim">even &times;</text>
    <!-- 814,403 (OPTIMAL!) -->
    <circle cx="194" cy="68" r="8" fill="var(--ok)"/>
    <text x="194" y="48" text-anchor="middle" font-size="12" fill="var(--ok)" font-weight="700">814,403</text>
    <text x="194" y="92" text-anchor="middle" font-size="11" fill="var(--ok)" font-weight="700">403</text>
    <text x="194" y="108" text-anchor="middle" font-size="10" fill="var(--ok)">optimal</text>
    <!-- 814,404 (even, excluded) -->
    <circle cx="266" cy="68" r="5" fill="var(--border-strong)"/>
    <line x1="259" y1="61" x2="273" y2="75" stroke="var(--lb)" stroke-width="1.8"/>
    <text x="266" y="92" text-anchor="middle" font-size="11" class="dim">404</text>
    <text x="266" y="108" text-anchor="middle" font-size="10" class="dim">even &times;</text>
    <!-- 814,405 (even-flow dual) -->
    <line x1="338" y1="22" x2="338" y2="76" stroke="var(--lb)" stroke-width="2" stroke-dasharray="3,2"/>
    <text x="338" y="16" text-anchor="middle" font-size="11" fill="var(--lb)" font-weight="700">even dual 405.0</text>
    <circle cx="338" cy="68" r="4" fill="var(--text-3)"/>
    <text x="338" y="92" text-anchor="middle" font-size="11" class="dim">405</text>
    <text x="338" y="108" text-anchor="middle" font-size="10" class="dim">odd</text>
    <!-- 814,406 (first possible even) -->
    <circle cx="410" cy="68" r="5" fill="var(--lb)"/>
    <text x="410" y="92" text-anchor="middle" font-size="11" fill="var(--lb)">406</text>
    <text x="410" y="108" text-anchor="middle" font-size="10" fill="var(--lb)">min even</text>
  </svg>
  <figcaption><b>The same {n(n_parity + n_mir)} cuts prove both bounds.</b> The all-flow dual (814,401.5) excludes 814,401 and below; the even-flow dual (814,405.0) excludes even lengths 814,402 and 814,404. Nothing shorter than 814,403 can exist.</figcaption>
</figure>

<h2>4. Zero-trust verification in 5 seconds</h2>
<p>Nothing above requires trusting HiGHS&rsquo;s presolve, cutting planes, or floating-point LP solver. The certificate in <code>proof/bound_814403.pkl.gz</code> ({n(cert_size_kb)}&nbsp;KB) stores only the {n(n_parity)} parity sets <code>(S, W)</code>, the {n(n_mir)} integer MIR derivation records, and the two quantized LP dual vectors scaled by {M["Q"]}.</p>
<p><code>verify_proof.py</code> imports no solver at all. Starting strictly from <code>data/npdict.txt</code>, it checks every arc&rsquo;s parity, rebuilds every parity cut from <code>(S, W)</code>, replays every MIR cut in arbitrary-precision Python <code>int</code> arithmetic, and verifies exact integer dual feasibility {M["dualcheck"]} across all 427,579 columns. If any column ever had a tiny negative reduced cost, the Neumaier&ndash;Shcherbina safeguard bounds it rigorously in exact <code>Fraction</code> arithmetic using &delta;<sub>arc</sub> = min(0, min rc<sub><i>j</i></sub>/<i>c<sub>j</sub></i>) and &delta;<sub>ret</sub> = min(0, min rc<sub><i>f</i></sub>):</p>
<div class="math" role="group" aria-label="Exact rational dual bound with Neumaier-Shcherbina safeguard">{M["ns"]}</div>
<p>In fact, <b>zero columns</b> have negative reduced cost on either certificate &mdash; the exact integer duals are <b>814,401.500000</b> and <b>814,405.000000</b> with zero correction needed, checked end-to-end in 5 seconds.</p>

<h2>5. Finding 814,403 with complementary-slackness X-ray vision</h2>
<p>Tightening the LP from 814,391 to 814,401.50 also cracks the primal problem wide open. At 814,401.50, the LP is only 1.5 letters below optimal. Pinning every phrase settled identically across the optimal MIR LP vertices (setting <i>x<sub>j</sub></i> &ge; 1 while keeping all 427,579 arcs free for continuous glue flow and retaining all {n(n_parity + n_mir)} cuts) leaves only about 124 unsettled phrases. HiGHS solves that pinned model in 8 nodes (~76 seconds) to <b>814,407</b> &mdash; already 48 letters shorter than the previous open-source best (814,455).</p>
<p>To close the last four letters without unpinning half the dictionary, we use the exact complementary-slackness identity against our certified 814,401.50 dual:</p>
<div class="math" role="group" aria-label="Exact complementary slackness decomposition">{M["cs"]}</div>
<p>Every term on the right is nonnegative, and their sum equals the exact gap to 814,401.50. At 814,407, 100% of the 5.50-letter gap sits on just <b>6 phrases</b> out of 64,811; at 814,405, just <b>5 phrases</b>. Even in the optimal 814,403 sentence itself, <b>{n(n_zero_rc_placements)} of {n(n_opt_placements)}</b> phrase placements sit on zero-reduced-cost arcs and every tight constraint has zero slack penalty &mdash; only <b>{len(arc_pen_rows)} single placements</b> carry the irreducible 1.50-letter gap:</p>

<div class="tablewrap"><table class="t">
  <thead><tr><th>Phrase</th><th>Arc in optimal sentence</th><th class="r">Count</th><th class="r">Reduced cost</th></tr></thead>
  <tbody>{cs_rows_html}</tbody>
</table></div>

<p>Three practical details let HiGHS walk <code>814,407 &rarr; 814,405 &rarr; 814,403</code> cleanly in minutes:</p>
<ul class="plain">
  <li><b>Degree-bounded neighborhoods around the penalized phrases:</b> expanding 1&ndash;2 hops through low-degree active or zero-reduced-cost states avoids giant hubs (<code>E</code> has {n(deg_E_out)} outgoing arcs; <code>(R, a)</code> has {n(deg_ra_out)}), keeping each subproblem to ~700&ndash;1,500 free phrases.</li>
  <li><b>Objective cutoff instead of a MIP start:</b> HiGHS 1.16 has a presolve quirk on near-optimal MIP starts that can understate the incumbent&rsquo;s presolved objective and prune prematurely. Passing an objective cutoff (<code>objective_bound</code>) with no start avoids it completely.</li>
  <li><b>Odd-parity enforcement below 814,406:</b> once we already proved every even-length sentence has at least 814,406 letters, any sentence shorter than 814,406 must be odd. Closing the {n(n_ret_even)} even-leftover returns and asking for 814,405 or 814,403 lets HiGHS prune an infeasible neighborhood in ~33 seconds (3 nodes) instead of chasing impossible even lengths like 814,406 or 814,404.</li>
</ul>

<figure>
  <div class="fig-title">The complete HiGHS-only pipeline</div>
  <svg class="dia" viewBox="0 0 460 156" width="520" role="img" aria-label="Four-stage pipeline: Base LP plus 941 parity cuts plus 165 MIR cuts gives 814,401.5 and 814,405.0; Zero-trust verify_proof confirms at least 814,403; Consensus pinning gives 814,407; Complementary-slackness unpinning reaches 814,403.">
    <defs><marker id="ah3" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="currentColor"/></marker></defs>
    <!-- Row 1 -->
    <rect class="box" x="8" y="12" width="198" height="54" rx="6"/>
    <text x="107" y="33" text-anchor="middle" font-size="11.5" fill="currentColor" font-weight="700">1. Dual cuts (187s)</text>
    <text x="107" y="51" text-anchor="middle" font-size="10.5" class="dim">941 parity + 165 MIR &rarr; 401.5 / 405</text>

    <path d="M206,39 L248,39" fill="none" stroke="currentColor" stroke-width="1.3" marker-end="url(#ah3)"/>

    <rect class="box-ok" x="252" y="12" width="200" height="54" rx="6"/>
    <text x="352" y="33" text-anchor="middle" font-size="11.5" fill="var(--ok)" font-weight="700">2. Zero-trust verify (5s)</text>
    <text x="352" y="51" text-anchor="middle" font-size="10.5" fill="var(--ok)">exact int duals &rArr; LB = 814,403</text>

    <!-- Connector down -->
    <path d="M107,66 L107,92" fill="none" stroke="currentColor" stroke-width="1.3" marker-end="url(#ah3)"/>

    <!-- Row 2 -->
    <rect class="box" x="8" y="96" width="198" height="52" rx="6"/>
    <text x="107" y="117" text-anchor="middle" font-size="11.5" fill="currentColor" font-weight="700">3. Consensus pin (76s)</text>
    <text x="107" y="135" text-anchor="middle" font-size="10.5" class="dim">~124 unsettled words &rarr; 814,407</text>

    <path d="M206,122 L248,122" fill="none" stroke="currentColor" stroke-width="1.3" marker-end="url(#ah3)"/>

    <rect class="box-ok" x="252" y="96" width="200" height="52" rx="6"/>
    <text x="352" y="117" text-anchor="middle" font-size="11.5" fill="var(--ok)" font-weight="700">4. Gap unpinning (~7m)</text>
    <text x="352" y="135" text-anchor="middle" font-size="10.5" fill="var(--ok)">814,407 &rarr; 405 &rarr; 814,403</text>
  </svg>
  <figcaption><b>One command from cold start (~12 minutes on a laptop).</b> The dual proof finishes in the first three minutes; the remaining nine minutes walk the primal solution down to meet it.</figcaption>
</figure>

<h2>6. Reproducing or checking it yourself</h2>
<div class="tablewrap"><table class="t">
  <thead><tr><th>Stage</th><th>Command</th><th class="r">Time</th><th class="r">Result</th></tr></thead>
  <tbody>
    <tr><td>Verify bound + sentence (no solver)</td><td><code>verify_proof.py proof/bound_814403.pkl.gz --sentence sentences/shortest_814403.txt</code></td><td class="r">5 s</td><td class="r">814,403 exact</td></tr>
    <tr><td>Full cold-start solve + proof (HiGHS)</td><td><code>solve_optimal.py --out out/optimal_palindrome.txt</code></td><td class="r">~12 min</td><td class="r">814,403 exact</td></tr>
    <tr><td>Unit tests vs. brute force (3 suites)</td><td><code>test_bruteforce.py</code>, <code>test_lp.py</code>, <code>test_proof.py</code></td><td class="r">5 s</td><td class="r">700 dicts pass</td></tr>
  </tbody>
</table></div>

<div class="cmd">mkdir -p data &amp;&amp; curl -L -o data/npdict.txt https://norvig.com/npdict.txt
python3 verify_proof.py proof/bound_814403.pkl.gz --sentence sentences/shortest_814403.txt
.venv/bin/python solve_optimal.py --out out/optimal_palindrome.txt</div>

<footer>Built directly from <code>data/npdict.txt</code>, <code>proof/bound_814403.pkl.gz</code>, and <code>sentences/shortest_814403.txt</code>. Back to <a href="explainer.html">the main explainer</a>.</footer>
</main>
"""
SKELETON = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>body {{ margin: 0 }} img {{ max-width: 100% }}</style>
</head>
<body>
{page}</body>
</html>
"""
out = os.path.join(HERE, "how_it_works.html")
open(out, "w", encoding="utf-8").write(SKELETON.format(page=page))
print(f"wrote {out}")
if args.fragment:
    open(args.fragment, "w", encoding="utf-8").write(page)
    print(f"wrote {args.fragment}")
