# 0/1 Knapsack Blitz entry: exact batch solver, pure Python standard library.
#
# Reads the single batch file in /input, writes one answer per case to the
# matching file in /output. Per case it picks the cheapest exact method:
#   - every usable item fits -> the total value
#   - branch and bound over density order with a fractional-knapsack bound,
#     under a node budget (random cases usually prove optimal in a few
#     hundred nodes)
#   - a DP over capacities or over values, packed into one big integer:
#     each DP cell is a fixed-width lane and a whole row update (shift,
#     add the item value to every lane, lane-wise max/min) is a handful of
#     C-speed big-integer operations
#   - a Pareto frontier, then meet in the middle, for the cases where both
#     the capacity and the total value are huge (few usable items)
# Before that, when there are many items and a small capacity, items are
# reduced per weight: at most W // w items of weight w can ever be taken,
# so only that many of the largest values per weight are kept.

import os
from bisect import bisect_right


def branch_bound(items, W, node_cap):
    # Density order must be exact for the fractional bound to be a true
    # upper bound: sort by float density, verify neighbours exactly, and
    # only fall back to exact fractions if the float order inverted a pair.
    it = sorted(items, key=lambda x: x[1] / x[0], reverse=True)
    for (w1, v1), (w2, v2) in zip(it, it[1:]):
        if v1 * w2 < v2 * w1:
            from fractions import Fraction
            it.sort(key=lambda x: Fraction(x[1], x[0]), reverse=True)
            break
    n = len(it)
    pw = [0] * (n + 1)
    pv = [0] * (n + 1)
    for i in range(n):
        pw[i + 1] = pw[i] + it[i][0]
        pv[i + 1] = pv[i] + it[i][1]
    best = 0
    room = W
    for w, v in it:
        if w <= room:
            room -= w
            best += v
    nodes = 0
    stack = [(0, W, 0)]
    while stack:
        i, room, val = stack.pop()
        nodes += 1
        if nodes > node_cap:
            return None
        if val > best:
            best = val
        while i < n and it[i][0] > room:
            i += 1
        if i >= n or room == 0:
            continue
        k = bisect_right(pw, pw[i] + room, i, n + 1) - 1
        bound = val + (pv[k] - pv[i])
        if k < n:
            w, v = it[k]
            bound += (room - (pw[k] - pw[i])) * v / w
        if bound <= best:
            continue
        w, v = it[i]
        stack.append((i + 1, room, val))
        stack.append((i + 1, room - w, val + v))
    return best


def lane_bits(max_value):
    # Lane width in bits, with the top bit of each lane left as a guard bit
    # above every value that can appear.
    return max(8, max_value.bit_length() + 1)


def swar_constants(count, L):
    if L % 8 == 0:
        lane_bytes = L // 8
        repunit = int.from_bytes(
            (b"\x01" + b"\x00" * (lane_bytes - 1)) * count, "little")
        full_mask = int.from_bytes(b"\xff" * (lane_bytes * count), "little")
    else:
        total_bits = L * count
        repunit = 1
        shift = L
        while shift < total_bits:
            repunit |= repunit << shift
            shift *= 2
        full_mask = (1 << total_bits) - 1
        repunit &= full_mask
    return repunit, repunit << (L - 1), full_mask


_cap_cache = {}
_val_cache = {}


def dp_capacity_swar(items, W, total_v):
    L = lane_bits(total_v)
    cached = _cap_cache.get((W, L)) if W <= 512 else None
    if cached is None:
        repunit, guard_mask, full_mask = swar_constants(W + 1, L)
        high_masks = {}
        if W <= 512:
            _cap_cache[(W, L)] = (repunit, guard_mask, full_mask, high_masks)
    else:
        repunit, guard_mask, full_mask, high_masks = cached
    dp = 0
    for w, v in items:
        hm = high_masks.get(w)
        if hm is None:
            hm = full_mask ^ ((1 << (w * L)) - 1)
            high_masks[w] = hm
        cand = ((dp << (w * L)) + v * repunit) & hm
        # Lane-wise max: the guard bit of dp + guard - cand is set exactly
        # in the lanes where dp >= cand; expand it to a full lane mask.
        m = (dp + guard_mask - cand) & guard_mask
        sel = m | (m - (m >> (L - 1)))
        dp = cand ^ ((dp ^ cand) & sel)
    return (dp >> (W * L)) & ((1 << (L - 1)) - 1)


def dp_value_swar(items, W, total_v, total_w):
    inf = total_w + 1
    L = lane_bits(inf + max(w for w, v in items))
    cached = _val_cache.get((total_v, L)) if total_v <= 512 else None
    if cached is None:
        repunit, guard_mask, full_mask = swar_constants(total_v + 1, L)
        cache = {}
        if total_v <= 512:
            _val_cache[(total_v, L)] = (repunit, guard_mask, full_mask, cache)
    else:
        repunit, guard_mask, full_mask, cache = cached
    dp = inf * repunit - inf  # lane 0 is 0, every other lane is INF
    for w, v in items:
        ent = cache.get(v)
        if ent is None:
            low_mask = (1 << (v * L)) - 1
            ent = (full_mask ^ low_mask, repunit & low_mask)
            cache[v] = ent
        hm, low_rep = ent
        cand = (((dp << (v * L)) + w * repunit) & hm) | (inf * low_rep)
        m = (dp + guard_mask - cand) & guard_mask
        sel = m | (m - (m >> (L - 1)))
        dp = dp ^ ((dp ^ cand) & sel)
    feasible = (W * repunit + guard_mask - dp) & guard_mask
    return (feasible.bit_length() - 1) // L


def frontier(items, W, work_budget):
    front = [(0, 0)]
    work = 0
    for w, v in items:
        work += len(front)
        if work > work_budget:
            return None
        shifted = [(fw + w, fv + v) for fw, fv in front if fw + w <= W]
        merged = []
        i = j = 0
        a, b = front, shifted
        while i < len(a) or j < len(b):
            if j >= len(b) or (i < len(a) and a[i][0] < b[j][0]):
                p = a[i]
                i += 1
            elif i >= len(a) or b[j][0] < a[i][0]:
                p = b[j]
                j += 1
            else:
                p = a[i] if a[i][1] >= b[j][1] else b[j]
                i += 1
                j += 1
            if not merged or p[1] > merged[-1][1]:
                merged.append(p)
        front = merged
    return front[-1][1]


def meet_in_middle(items, W, total_v):
    vbits = total_v.bit_length()
    vmask = (1 << vbits) - 1

    def subsets(part):
        keys = [0]
        for w, v in part:
            delta = (w << vbits) | v
            keys += [x + delta for x in keys]
        return keys

    half = len(items) // 2
    akeys = subsets(items[:half])
    bw = []
    bv = []
    best = -1
    for key in sorted(subsets(items[half:])):
        v = key & vmask
        if v > best:
            bw.append(key >> vbits)
            bv.append(v)
            best = v
    return max((key & vmask) + bv[bisect_right(bw, W - (key >> vbits)) - 1]
               for key in akeys if (key >> vbits) <= W)


def reduce_by_weight(items, W):
    if W <= 4096:
        groups = [[] for _ in range(W + 1)]
        for w, v in items:
            groups[w].append(v)
        grouped = enumerate(groups)
    else:
        by_weight = {}
        for w, v in items:
            if w in by_weight:
                by_weight[w].append(v)
            else:
                by_weight[w] = [v]
        grouped = by_weight.items()
    out = []
    for w, vs in grouped:
        if not vs:
            continue
        k = W // w
        if len(vs) > k:
            vs.sort(reverse=True)
            del vs[k:]
        out += [(w, v) for v in vs]
    return out


def reduce_by_value(items, W):
    # Per value v, a feasible set holds only items whose weights sum to at
    # most W, so keeping the lightest items of each value while their
    # cumulative weight fits is enough.
    groups = {}
    for w, v in items:
        if v in groups:
            groups[v].append(w)
        else:
            groups[v] = [w]
    out = []
    for v, ws in groups.items():
        ws.sort()
        room = W
        for w in ws:
            if w > room:
                break
            room -= w
            out.append((w, v))
    return out


def solve(items, W):
    n = len(items)
    if n > 8 * (W + 1) and W <= 100000:
        items = reduce_by_weight(items, W)
        n = len(items)
    total_w = sum(w for w, v in items)
    total_v = sum(v for w, v in items)
    if total_w <= W:
        return total_v
    if n <= 16 and W <= 128:
        return dp_capacity_swar(items, W, total_v)
    if n <= 2000 and not (n >= 100 and max(v for w, v in items) <= 10):
        ans = branch_bound(items, W, 1500)
        if ans is not None:
            return ans
    if W > 200000 and total_v > 200000:
        ans = frontier(items, W, 30000)
        if ans is not None:
            return ans
        return meet_in_middle(items, W, total_v)
    cap_cost = (W + 1) * lane_bits(total_v)
    val_cost = (total_v + 1) * lane_bits(total_w + max(w for w, v in items))
    if cap_cost <= val_cost:
        return dp_capacity_swar(items, W, total_v)
    if n >= 100:
        items = reduce_by_value(items, W)
        total_w = sum(w for w, v in items)
        total_v = sum(v for w, v in items)
        if total_w <= W:
            return total_v
    return dp_value_swar(items, W, total_v, total_w)


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    name = os.listdir(in_dir)[0]
    with open(os.path.join(in_dir, name), "rb") as f:
        nums = list(map(int, f.read().split()))
    answers = []
    i = 1
    for _ in range(nums[0]):
        N = nums[i]
        W = nums[i + 1]
        i += 2
        ws = nums[i:i + 2 * N:2]
        vs = nums[i + 1:i + 2 * N:2]
        i += 2 * N
        if sum(ws) <= W:
            answers.append(str(sum(vs)))
            continue
        items = [(w, v) for w, v in zip(ws, vs) if w <= W and v]
        answers.append(str(solve(items, W)))
    os.umask(0o022)
    os.makedirs(out_dir, mode=0o755, exist_ok=True)
    out_name = name[:-3] + ".out" if name.endswith(".in") else name + ".out"
    out_path = os.path.join(out_dir, out_name)
    with open(out_path, "w") as f:
        f.write("\n".join(answers) + "\n")
    os.chmod(out_path, 0o644)


main()
