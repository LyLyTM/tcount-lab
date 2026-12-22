"""Exact small-scale simulation of parity-table T-count optimization.

Reconstruction (only the abstract of arXiv:2612.34038 was read): a parity
table is a multiset of columns c_j in GF(2)^n, stored as integer bitmasks.
Each column stands for one T gate on that parity, so the T-count of the
table is its number of columns.  Two exact mechanisms are modelled:

* Nullspace dependencies: if a subset of columns XORs to zero, one column
  of the subset is the XOR of the rest and can be dropped while preserving
  the span.  Iterating ends at a basis, so exactly ``m - rank`` columns are
  droppable regardless of order; which columns survive (and their total
  Hamming weight, a CNOT-cost proxy) does depend on the choices.  The
  minimum-weight surviving basis is a matroid basis problem.
* Candidate pair selection: a merge replaces a pair (a, b) by (a^b, b)
  (invertible, span- and count-preserving) and is useful when it lowers
  total weight.  The candidate kernel must find the best pair; we compare
  materialising every candidate against storing only pair indices,
  regenerating candidates on demand, and hash-partitioning them into
  subsets -- counting exact memory peaks, regenerations and subset sizes.

The GF(2^k) multiplier table mirrors the abstract's GF(2^256) example at
small k: columns are the monomials a_i*b_j, rows are output bits, and a
column marks which output bits contain that monomial (polynomial basis,
reduction by a fixed irreducible polynomial).
"""
from __future__ import annotations

import hashlib
import itertools
import random
from fractions import Fraction


def weight(x: int) -> int:
    return bin(x).count("1")


# ---------------------------------------------------------------- GF(2) core

def rref(rows: list[int], ncols: int) -> tuple[list[int], list[int]]:
    """Reduced row echelon form over GF(2); rows are bitmasks over ncols bits.

    Returns (nonzero rows, pivot column indices).  Bit-packed: each row
    operation is one integer XOR.
    """
    rows = [r for r in rows if r]
    pivots: list[int] = []
    r = 0
    for c in range(ncols - 1, -1, -1):
        piv = next((i for i in range(r, len(rows)) if (rows[i] >> c) & 1), None)
        if piv is None:
            continue
        rows[r], rows[piv] = rows[piv], rows[r]
        for i in range(len(rows)):
            if i != r and ((rows[i] >> c) & 1):
                rows[i] ^= rows[r]
        pivots.append(c)
        r += 1
        if r == len(rows):
            break
    return rows[:r], pivots


def rank_of(columns: list[int], n: int) -> int:
    """Rank of the column set, via RREF of the transposed (row) view."""
    rows = []
    for bit in range(n):
        row = 0
        for j, c in enumerate(columns):
            if (c >> bit) & 1:
                row |= 1 << j
        rows.append(row)
    _, pivots = rref(rows, len(columns))
    return len(pivots)


def nullspace_basis(columns: list[int], n: int) -> list[int]:
    """Basis of {x in GF(2)^m : sum_j x_j c_j = 0}, as bitmasks over m bits."""
    m = len(columns)
    rows = []
    for bit in range(n):
        row = 0
        for j, c in enumerate(columns):
            if (c >> bit) & 1:
                row |= 1 << j
        rows.append(row)
    rr, pivots = rref(rows, m)
    pivot_set = set(pivots)
    basis = []
    for free in range(m):
        if free in pivot_set:
            continue
        vec = 1 << free
        for row, p in zip(rr, pivots):
            if (row >> free) & 1:
                vec |= 1 << p
        basis.append(vec)
    return basis


def xor_of_subset(columns: list[int], subset_mask: int) -> int:
    acc = 0
    j = 0
    while subset_mask:
        if subset_mask & 1:
            acc ^= columns[j]
        subset_mask >>= 1
        j += 1
    return acc


def in_span(columns: list[int], n: int, target: int) -> bool:
    return rank_of(columns + [target], n) == rank_of(columns, n)


# ------------------------------------------------------- multiplier tables

# Irreducible polynomials (including the x^k term) for small k.
IRREDUCIBLE = {2: 0b111, 3: 0b1011, 4: 0b10011, 5: 0b100101,
               6: 0b1000011, 8: 0b100011101}


def multiplier_table(k: int) -> list[int]:
    """Parity table of a GF(2^k) multiplier: k^2 columns over k output rows.

    Column (i, j) has bit t set iff monomial a_i*b_j contributes to output
    bit t after reduction modulo the irreducible polynomial.
    """
    poly = IRREDUCIBLE[k]
    cols = []
    for i in range(k):
        for j in range(k):
            # x^(i+j) reduced mod poly
            v = 1 << (i + j)
            for deg in range(2 * k - 2, k - 1, -1):
                if (v >> deg) & 1:
                    v ^= poly << (deg - k)
            cols.append(v)
    return cols


def random_table(n: int, m: int, seed: int) -> list[int]:
    rng = random.Random(seed)
    return [rng.randrange(1, 1 << n) for _ in range(m)]


# ------------------------------------------- dependency dropping / T-count

def drop_dependencies(columns: list[int], n: int, strategy: str) -> list[int]:
    """Drop columns inside nullspace dependencies until independent.

    strategy: 'first' drops the lowest-index column of a dependency,
    'heaviest' drops the heaviest column of a dependency.  Returns the
    surviving columns (order preserved).  Final count is always the rank.
    """
    cols = list(columns)
    while True:
        basis = nullspace_basis(cols, n)
        if not basis:
            return cols
        dep = basis[0]
        members = [j for j in range(len(cols)) if (dep >> j) & 1]
        if strategy == "first":
            drop = members[0]
        elif strategy == "heaviest":
            drop = max(members, key=lambda j: (weight(cols[j]), -j))
        elif strategy == "lightest":
            drop = min(members, key=lambda j: (weight(cols[j]), j))
        else:
            raise ValueError(strategy)
        cols.pop(drop)


def min_weight_basis_greedy(columns: list[int], n: int) -> list[int]:
    """Minimum total-weight basis subset: matroid greedy by ascending weight."""
    order = sorted(range(len(columns)), key=lambda j: (weight(columns[j]), j))
    chosen: list[int] = []
    for j in order:
        if rank_of([columns[t] for t in chosen] + [columns[j]], n) > len(chosen):
            chosen.append(j)
    return [columns[j] for j in sorted(chosen)]


def min_weight_basis_bruteforce(columns: list[int], n: int) -> list[int]:
    r = rank_of(columns, n)
    best = None
    for subset in itertools.combinations(range(len(columns)), r):
        cols = [columns[j] for j in subset]
        if rank_of(cols, n) == r:
            key = (sum(weight(c) for c in cols), subset)
            if best is None or key < best[0]:
                best = (key, cols)
    return best[1]


def min_dependency(columns: list[int], n: int) -> int | None:
    """Smallest subset of columns XORing to zero (circuit), brute force."""
    m = len(columns)
    for size in range(1, m + 1):
        for subset in itertools.combinations(range(m), size):
            acc = 0
            for j in subset:
                acc ^= columns[j]
            if acc == 0:
                return size
    return None


# ------------------------------------------------ candidate pair selection

def pair_gain(a: int, b: int) -> int:
    """Weight saved by merging (a, b) -> (a^b, b); also try (a, a^b)."""
    return weight(a) + weight(b) - weight(a ^ b) - min(weight(a), weight(b))


def best_pair_materialised(columns: list[int]) -> tuple[tuple[int, int, int], int]:
    """Build every candidate (gain, i, j) in memory, then take the max.

    Tie-breaking: highest gain, then smallest i, then smallest j.
    Returns ((gain, i, j), peak_candidates_stored).
    """
    cands = []
    m = len(columns)
    for i in range(m):
        for j in range(i + 1, m):
            cands.append((pair_gain(columns[i], columns[j]), -i, -j))
    best = max(cands)
    return (best[0], -best[1], -best[2]), len(cands)


def best_pair_partitioned(columns: list[int], n_subsets: int,
                          ) -> tuple[tuple[int, int, int], dict]:
    """Store only pair indices partitioned by hash of the XOR value.

    Candidates are regenerated subset by subset; only one subset's
    candidates are materialised at a time.  Returns the same best pair as
    the materialised version plus exact bookkeeping.
    """
    m = len(columns)
    subsets: list[list[tuple[int, int]]] = [[] for _ in range(n_subsets)]
    for i in range(m):
        for j in range(i + 1, m):
            h = int.from_bytes(
                hashlib.sha256((columns[i] ^ columns[j]).to_bytes(8, "little")
                               ).digest()[:8], "little")
            subsets[h % n_subsets].append((i, j))
    best = None
    regenerated = 0
    peak = 0
    for subset in subsets:
        cands = []
        for i, j in subset:
            regenerated += 1
            cands.append((pair_gain(columns[i], columns[j]), -i, -j))
        peak = max(peak, len(cands))
        if cands:
            cand = max(cands)
            if best is None or cand > best:
                best = cand
    stats = {
        "subsets": n_subsets,
        "max_subset": max(len(s) for s in subsets),
        "min_subset": min(len(s) for s in subsets),
        "peak_candidates_stored": peak,
        "regenerated": regenerated,
        "index_entries": sum(len(s) for s in subsets),
    }
    return (best[0], -best[1], -best[2]), stats


def greedy_merge(columns: list[int], max_steps: int = 10000) -> tuple[list[int], int]:
    """Repeatedly apply the best positive-gain pair merge; returns (cols, steps)."""
    cols = list(columns)
    steps = 0
    while steps < max_steps:
        (gain, i, j), _ = best_pair_materialised(cols)
        if gain <= 0:
            break
        # keep the lighter of the pair, replace the heavier by the XOR
        if weight(cols[i]) <= weight(cols[j]):
            cols[j] = cols[i] ^ cols[j]
        else:
            cols[i] = cols[i] ^ cols[j]
        steps += 1
    return cols, steps


def optimal_merge_weight_bruteforce(columns: list[int], max_depth: int) -> int:
    """BFS over merge sequences (small tables): min total weight reachable."""
    start = tuple(sorted(columns))
    seen = {start}
    frontier = [start]
    best = sum(weight(c) for c in start)
    for _ in range(max_depth):
        nxt = []
        for state in frontier:
            cols = list(state)
            for i in range(len(cols)):
                for j in range(len(cols)):
                    if i == j:
                        continue
                    new = list(cols)
                    new[j] = cols[i] ^ cols[j]
                    key = tuple(sorted(new))
                    if key not in seen:
                        seen.add(key)
                        nxt.append(key)
                        best = min(best, sum(weight(c) for c in key))
        frontier = nxt
        if not frontier:
            break
    return best


# ------------------------------------------------------------- op counting

def rref_op_counts(n: int, m: int, seed: int) -> dict:
    """Count elementary ops: bit-packed integer XOR vs per-bit GF(2) ops."""
    cols = random_table(n, m, seed)
    rows = []
    for bit in range(n):
        row = 0
        for j, c in enumerate(cols):
            if (c >> bit) & 1:
                row |= 1 << j
        rows.append(row)
    # bit-packed elimination, counting row XORs
    work = [r for r in rows if r]
    packed_xors = 0
    r = 0
    for c in range(m - 1, -1, -1):
        piv = next((i for i in range(r, len(work)) if (work[i] >> c) & 1), None)
        if piv is None:
            continue
        work[r], work[piv] = work[piv], work[r]
        for i in range(len(work)):
            if i != r and ((work[i] >> c) & 1):
                work[i] ^= work[r]
                packed_xors += 1
        r += 1
        if r == len(work):
            break
    return {
        "n": n, "m": m, "rank": r,
        "packed_row_xors": packed_xors,
        "per_bit_ops": packed_xors * m,
        "ratio": Fraction(packed_xors * m, packed_xors) if packed_xors else None,
    }
