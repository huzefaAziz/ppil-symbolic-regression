import math
import random
from dataclasses import dataclass
from typing import List, Tuple, Optional, Any

# -----------------------------
# Tiny expression language
# -----------------------------

class Expr:
    def eval(self, x):
        raise NotImplementedError

    def motifs(self):
        # Return motif counts as a dict: {'add': c, 'mul': c, 'sin': c, 'poly': c, 'depth': d}
        raise NotImplementedError

    def pretty(self):
        raise NotImplementedError

    def copy(self):
        raise NotImplementedError

class Var(Expr):
    def eval(self, x):
        return x

    def motifs(self):
        return {'add': 0, 'mul': 0, 'sin': 0, 'poly': 0, 'depth': 1}

    def pretty(self):
        return "x"

    def copy(self):
        return Var()

class Const(Expr):
    def __init__(self, c: float):
        self.c = float(c)

    def eval(self, x):
        return self.c

    def motifs(self):
        return {'add': 0, 'mul': 0, 'sin': 0, 'poly': 0, 'depth': 1}

    def pretty(self):
        return f"{self.c:.3g}"

    def copy(self):
        return Const(self.c)

class Add(Expr):
    def __init__(self, a: Expr, b: Expr):
        self.a = a
        self.b = b

    def eval(self, x):
        return self.a.eval(x) + self.b.eval(x)

    def motifs(self):
        A = self.a.motifs()
        B = self.b.motifs()
        return {
            'add': A['add'] + B['add'] + 1,
            'mul': A['mul'] + B['mul'],
            'sin': A['sin'] + B['sin'],
            'poly': A['poly'] + B['poly'],
            'depth': max(A['depth'], B['depth']) + 1
        }

    def pretty(self):
        return f"({self.a.pretty()} + {self.b.pretty()})"

    def copy(self):
        return Add(self.a.copy(), self.b.copy())

class Mul(Expr):
    def __init__(self, a: Expr, b: Expr):
        self.a = a
        self.b = b

    def eval(self, x):
        return self.a.eval(x) * self.b.eval(x)

    def motifs(self):
        A = self.a.motifs()
        B = self.b.motifs()
        return {
            'add': A['add'] + B['add'],
            'mul': A['mul'] + B['mul'] + 1,
            'sin': A['sin'] + B['sin'],
            'poly': A['poly'] + B['poly'],
            'depth': max(A['depth'], B['depth']) + 1
        }

    def pretty(self):
        return f"({self.a.pretty()} * {self.b.pretty()})"

    def copy(self):
        return Mul(self.a.copy(), self.b.copy())

class Sin(Expr):
    def __init__(self, a: Expr):
        self.a = a

    def eval(self, x):
        return math.sin(self.a.eval(x))

    def motifs(self):
        A = self.a.motifs()
        return {
            'add': A['add'],
            'mul': A['mul'],
            'sin': A['sin'] + 1,
            'poly': A['poly'],
            'depth': A['depth'] + 1
        }

    def pretty(self):
        return f"sin({self.a.pretty()})"

    def copy(self):
        return Sin(self.a.copy())

class Poly(Expr):
    # Polynomial of fixed degree k with scalar coefficients, in Horner form
    def __init__(self, coeffs: List[float], var: Expr):
        self.coeffs = list(coeffs)  # [a0, a1, ..., ak]
        self.var = var

    def eval(self, x):
        v = self.var.eval(x)
        out = 0.0
        for c in reversed(self.coeffs):
            out = out * v + c
        return out

    def motifs(self):
        A = self.var.motifs()
        deg = max(0, len(self.coeffs) - 1)
        # Approximate poly motif count by degree
        return {
            'add': A['add'] + deg,
            'mul': A['mul'] + deg,
            'sin': A['sin'],
            'poly': A['poly'] + 1,
            'depth': A['depth'] + 1
        }

    def pretty(self):
        # string in simple expanded form (approx)
        return f"poly{len(self.coeffs)-1}({self.var.pretty()})"

    def copy(self):
        return Poly(list(self.coeffs), self.var.copy())

# -----------------------------
# Dataset and loss
# -----------------------------

@dataclass
class Example:
    x: float
    y: float

def mse(expr: Expr, D: List[Example]) -> float:
    if not D:
        return 0.0
    s = 0.0
    for e in D:
        try:
            yhat = expr.eval(e.x)
            if math.isnan(yhat) or math.isinf(yhat):
                return float('inf')
            s += (yhat - e.y) ** 2
        except Exception:
            return float('inf')
    return s / len(D)

# -----------------------------
# Partition-style prior
# -----------------------------

def motif_vector(expr: Expr) -> List[int]:
    m = expr.motifs()
    return [m['add'], m['mul'], m['sin'], m['poly'], m['depth']]

def partition_prior(expr: Expr, theta=None) -> float:
    # A simple convex penalty that prefers concentrated motif usage and shallow depth.
    # Lower is better; think of it as -log p(c_vec | m).
    v = motif_vector(expr)
    total = sum(v[:-1]) + 1e-6
    depth = v[-1]
    # Encourage sparsity in operations and small depth
    l1 = sum(v[:-1])
    l2 = sum(ci * ci for ci in v[:-1])
    penalty = 0.3 * l1 + 0.05 * l2 + 0.4 * max(0, depth - 4)
    return penalty

# -----------------------------
# Objective
# -----------------------------

def objective(expr: Expr, D: List[Example], lam: float) -> float:
    return mse(expr, D) + lam * partition_prior(expr)

# -----------------------------
# Beam search: expand candidates
# -----------------------------

def rand_const():
    # Small library of constants
    pool = [-2, -1, -0.5, -0.25, 0, 0.25, 0.5, 1, 2, math.pi, math.e]
    return Const(random.choice(pool))

def expand(exprs: List[Expr], max_new=100) -> List[Expr]:
    out = []
    base_atoms = [Var(), rand_const()]
    for e in exprs:
        # Unary expansions
        out.append(e)
        out.append(Sin(e.copy()))
        # Binary with atoms
        for a in base_atoms:
            out.append(Add(e.copy(), a.copy()))
            out.append(Add(a.copy(), e.copy()))
            out.append(Mul(e.copy(), a.copy()))
            out.append(Mul(a.copy(), e.copy()))
        # Combine with other exprs (limited)
        if len(exprs) < 10:
            for f in exprs[:5]:
                if f is e: 
                    continue
                out.append(Add(e.copy(), f.copy()))
                out.append(Mul(e.copy(), f.copy()))
        # Poly wrapper (small degrees)
        for deg in [1, 2, 3]:
            coeffs = [random.uniform(-1, 1) for _ in range(deg + 1)]
            out.append(Poly(coeffs, e.copy()))
    # Add standalone atoms
    out.extend(base_atoms)
    # Deduplicate structurally via pretty()
    uniq = {}
    for e in out:
        uniq[e.pretty()] = e
    cand = list(uniq.values())
    random.shuffle(cand)
    return cand[:max_new]

# -----------------------------
# Ramanujan-style transforms
# -----------------------------

def regroup_additions(expr: Expr) -> Optional[Expr]:
    # (a + (a + b)) -> (2*a + b), crude heuristic on strings and patterns
    # Focus on patterns of Add(Const, something) and Add(Var, Var)
    if isinstance(expr, Add):
        a, b = expr.a, expr.b
        # Flatten nested adds
        flat = flatten_add(expr)
        # Count occurrences by pretty signature
        counts = {}
        for t in flat:
            counts[t.pretty()] = counts.get(t.pretty(), 0) + 1
        # If any repeated term exists, compress one repetition into a Mul(Const(2), term)
        for term_str, cnt in counts.items():
            if cnt >= 2:
                term = next(t for t in flat if t.pretty() == term_str)
                # remove two occurrences and add 2*term
                remaining = []
                removed = 0
                for t in flat:
                    if t.pretty() == term_str and removed < 2:
                        removed += 1
                    else:
                        remaining.append(t)
                new_expr = Mul(Const(2.0), term.copy())
                for r in remaining:
                    new_expr = Add(new_expr, r.copy())
                return new_expr
    return None

def flatten_add(expr: Expr) -> List[Expr]:
    if isinstance(expr, Add):
        return flatten_add(expr.a) + flatten_add(expr.b)
    return [expr]

def continued_fraction_like(expr: Expr) -> Optional[Expr]:
    # Heuristic: if expr is Add(Const c, Mul(Const d, Var)), try to rewrite as
    # Poly([c, d], Var) or vice versa.
    if isinstance(expr, Add) and isinstance(expr.a, Const) and isinstance(expr.b, Mul):
        if isinstance(expr.b.a, Const) and isinstance(expr.b.b, Var):
            c = expr.a.c
            d = expr.b.a.c
            return Poly([c, d], Var())
    if isinstance(expr, Add) and isinstance(expr.b, Const) and isinstance(expr.a, Mul):
        if isinstance(expr.a.a, Const) and isinstance(expr.a.b, Var):
            c = expr.b.c
            d = expr.a.a.c
            return Poly([c, d], Var())
    return None

def symmetry_lifting(expr: Expr) -> Optional[Expr]:
    # If expr is odd-like around 0 (heuristic), propose Sin-like or Mul(Const, Var)
    # This is a toy guess: if MSE to k*x on a probe grid is small, rewrite as k*x
    grid = [-1.0, -0.5, 0.0, 0.5, 1.0]
    vals = [expr.eval(x) for x in grid]
    xs = grid
    # Fit k minimizing sum (k*x - y)^2
    denom = sum(x*x for x in xs)
    if denom == 0:
        return None
    k = sum(x*y for x, y in zip(xs, vals)) / denom
    err = sum((k*x - y)**2 for x, y in zip(xs, vals)) / len(xs)
    if err < 1e-3:
        return Mul(Const(k), Var())
    return None

def ramanujan_transforms(expr: Expr) -> List[Expr]:
    proposals = []
    for fn in (regroup_additions, continued_fraction_like, symmetry_lifting):
        try:
            p = fn(expr)
            if p is not None:
                proposals.append(p)
        except Exception:
            pass
    # Dedup
    uniq = {}
    for p in proposals:
        uniq[p.pretty()] = p
    return list(uniq.values())

# -----------------------------
# Active querying (disagreement)
# -----------------------------

def predict_on_grid(exprs: List[Expr], x: float) -> List[float]:
    out = []
    for e in exprs:
        try:
            out.append(e.eval(x))
        except Exception:
            out.append(float('inf'))
    return out

def disagreement(exprs: List[Expr], x: float) -> float:
    ys = predict_on_grid(exprs, x)
    ys = [y for y in ys if math.isfinite(y)]
    if not ys:
        return 0.0
    mu = sum(ys) / len(ys)
    return sum((y - mu) ** 2 for y in ys) / len(ys)

def query_plan(beam: List[Expr], budget: int, x_domain=(-2.0, 2.0)) -> List[Example]:
    S = []
    for _ in range(budget):
        # choose x maximizing disagreement over a random pool
        xs = [random.uniform(*x_domain) for _ in range(64)]
        x_star = max(xs, key=lambda x: disagreement(beam, x))
        # oracle: here we simulate a ground-truth function; replace with real labels as needed
        y_star = ground_truth(x_star)
        S.append(Example(x_star, y_star))
    return S

# -----------------------------
# Beam search loop
# -----------------------------

def beam_step(beam: List[Expr], D: List[Example], lam: float, K: int) -> List[Expr]:
    cands = expand(beam, max_new=200)
    # Add Ramanujan transforms
    for b in beam:
        for p in ramanujan_transforms(b):
            cands.append(p)
    # Score
    scored = []
    for c in cands:
        val = objective(c, D, lam)
        if math.isfinite(val):
            scored.append((val, c))
    scored.sort(key=lambda t: t[0])
    # Keep unique by pretty
    uniq = {}
    out = []
    for val, c in scored:
        k = c.pretty()
        if k not in uniq:
            uniq[k] = True
            out.append(c)
        if len(out) >= K:
            break
    return out

def learn_ppil(D: List[Example], K=32, lam=0.2, q_per_iter=0, iters=20, verbose=True) -> Expr:
    beam = [Var(), rand_const()]
    best = beam[0]
    best_val = objective(best, D, lam)
    for it in range(iters):
        beam = beam_step(beam, D, lam, K)
        # Optional active queries
        if q_per_iter > 0:
            S = query_plan(beam, q_per_iter)
            D = D + S
        # Track best
        for b in beam:
            val = objective(b, D, lam)
            if val < best_val:
                best_val = val
                best = b
        if verbose:
            print(f"Iter {it+1:02d} | best obj {best_val:.6f} | best {best.pretty()}")
    return best

# -----------------------------
# Ground truth (for demo)
# -----------------------------

def ground_truth(x: float) -> float:
    # A simple target: y = 2*x + 0.5*sin(x)
    return 2.0 * x + 0.5 * math.sin(x)

def make_dataset(n=20, x_domain=(-2.0, 2.0), noise=0.0) -> List[Example]:
    D = []
    for _ in range(n):
        x = random.uniform(*x_domain)
        y = ground_truth(x) + random.gauss(0, noise)
        D.append(Example(x, y))
    return D

# -----------------------------
# Demo
# -----------------------------

if __name__ == "__main__":
    random.seed(0)
    D = make_dataset(n=25, noise=0.0)
    best = learn_ppil(D, K=40, lam=0.15, q_per_iter=0, iters=25, verbose=True)
    print("Final best:", best.pretty())
    # Evaluate on a few points
    test_xs = [-2, -1, -0.5, 0, 0.5, 1, 2]
    print("x, y_true, y_pred")
    for x in test_xs:
        yt = ground_truth(x)
        yp = best.eval(x)
        print(f"{x: .2f}, {yt: .4f}, {yp: .4f}")