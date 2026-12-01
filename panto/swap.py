"""Hardware-aware swap scheduling, pinning budget, two-tier vocab, and FSM jump-forward helpers (Papers 89, 90, 95)."""
import heapq
import re


def _compress_chain(chain):
    out = []
    for x in chain:
        if not out or out[-1] != x:
            out.append(x)
    return out


def _greedy_base_schedule(chains, t_base, t_adp):
    """Greedy fallback: stay on current base, run all ready adapters, then pick base with most ready chains."""
    ptrs = [0] * len(chains)
    cur_b, cur_a = None, None
    schedule = []
    total_cost = 0.0
    while any(ptrs[i] < len(chains[i]) for i in range(len(chains))):
        ready_b = [i for i in range(len(chains)) if ptrs[i] < len(chains[i]) and chains[i][ptrs[i]][0] == cur_b]
        if not ready_b:
            counts = {}
            for i in range(len(chains)):
                if ptrs[i] < len(chains[i]):
                    b = chains[i][ptrs[i]][0]
                    counts[b] = counts.get(b, 0) + 1
            cur_b = max(counts.items(), key=lambda kv: (kv[1], kv[0]))[0]
            cur_a = None
        while True:
            ready_b = [i for i in range(len(chains)) if ptrs[i] < len(chains[i]) and chains[i][ptrs[i]][0] == cur_b]
            if not ready_b:
                break
            same_a = [i for i in ready_b if chains[i][ptrs[i]][1] == cur_a]
            if not same_a:
                acounts = {}
                for i in ready_b:
                    a = chains[i][ptrs[i]][1]
                    acounts[a] = acounts.get(a, 0) + 1
                nxt_a = max(acounts.items(), key=lambda kv: (kv[1], kv[0]))[0]
                total_cost += t_adp if cur_a is not None else (t_base + t_adp)
                cur_a = nxt_a
                schedule.append((cur_b, cur_a))
                same_a = [i for i in ready_b if chains[i][ptrs[i]][1] == cur_a]
            for i in same_a:
                while ptrs[i] < len(chains[i]) and chains[i][ptrs[i]] == (cur_b, cur_a):
                    ptrs[i] += 1
    return schedule, total_cost


def hw_scs_schedule(chains, t_base, t_adp, max_expansions=200000):
    """Exact A* Hierarchical Weighted SCS (Paper 89) over independent chains of (base, adapter) pairs.
    Falls back to greedy base bundling if max_expansions is exceeded.
    Returns (schedule_list_of_pairs, total_load_cost).
    """
    comp = [_compress_chain(c) for c in chains if c]
    if not comp:
        return [], 0.0
    m = len(comp)
    lengths = tuple(len(c) for c in comp)
    start_pos = (0,) * m

    suf_bases = [[set() for _ in range(lengths[i] + 1)] for i in range(m)]
    suf_pairs = [[set() for _ in range(lengths[i] + 1)] for i in range(m)]
    suf_base_runs = [[0 for _ in range(lengths[i] + 1)] for i in range(m)]
    for i in range(m):
        for k in range(lengths[i] - 1, -1, -1):
            b, a = comp[i][k]
            suf_bases[i][k] = suf_bases[i][k + 1] | {b}
            suf_pairs[i][k] = suf_pairs[i][k + 1] | {(b, a)}
            suf_base_runs[i][k] = 1 if k == lengths[i] - 1 else (
                suf_base_runs[i][k + 1] + (1 if comp[i][k + 1][0] != b else 0)
            )

    def h(pos, cur_b, cur_a):
        rem_b, rem_p = set(), set()
        max_b, max_p = 0, 0
        for i in range(m):
            p = pos[i]
            if p < lengths[i]:
                rem_b |= suf_bases[i][p]
                rem_p |= suf_pairs[i][p]
                bl = suf_base_runs[i][p] - (1 if comp[i][p][0] == cur_b else 0)
                if bl > max_b:
                    max_b = bl
                pl = (lengths[i] - p) - (1 if comp[i][p] == (cur_b, cur_a) else 0)
                if pl > max_p:
                    max_p = pl
        need_b = max(len(rem_b - ({cur_b} if cur_b is not None else set())), max_b)
        need_p = max(len(rem_p - ({(cur_b, cur_a)} if cur_b is not None else set())), max_p)
        return need_b * t_base + need_p * t_adp

    start_state = (start_pos, None, None)
    pq = [(h(start_pos, None, None), 0.0, start_state)]
    best_g = {start_state: 0.0}
    parent = {}
    expansions = 0

    while pq:
        _, g, state = heapq.heappop(pq)
        pos, cur_b, cur_a = state
        if pos == lengths:
            seq = []
            cur = state
            while cur != start_state:
                prev, loaded = parent[cur]
                if loaded is not None:
                    seq.append(loaded)
                cur = prev
            seq.reverse()
            return seq, g
        if g > best_g.get(state, 1e18) + 1e-12:
            continue
        expansions += 1
        if expansions > max_expansions:
            return _greedy_base_schedule(comp, t_base, t_adp)

        avail = {comp[i][pos[i]] for i in range(m) if pos[i] < lengths[i]}
        if (cur_b, cur_a) in avail:
            nxt_pos = tuple(pos[i] + 1 if (pos[i] < lengths[i] and comp[i][pos[i]] == (cur_b, cur_a)) else pos[i] for i in range(m))
            nxt_state = (nxt_pos, cur_b, cur_a)
            if g < best_g.get(nxt_state, 1e18) - 1e-12:
                best_g[nxt_state] = g
                parent[nxt_state] = (state, None)
                heapq.heappush(pq, (g + h(nxt_pos, cur_b, cur_a), g, nxt_state))
            continue

        for b, a in avail:
            dt = t_adp if b == cur_b else (t_base + t_adp)
            nxt_pos = tuple(pos[i] + 1 if (pos[i] < lengths[i] and comp[i][pos[i]] == (b, a)) else pos[i] for i in range(m))
            nxt_state = (nxt_pos, b, a)
            ng = g + dt
            if ng < best_g.get(nxt_state, 1e18) - 1e-12:
                best_g[nxt_state] = ng
                parent[nxt_state] = (state, (b, a))
                heapq.heappush(pq, (ng + h(nxt_pos, b, a), ng, nxt_state))

    return _greedy_base_schedule(comp, t_base, t_adp)


def freq_optimal_pin_order(objects, budget_bytes):
    """Theorem 2 (Paper 89): optimal pinning order depends solely on reload frequency f_i, independent of size W_i.
    objects: iterable of (name, size_bytes, freq_per_s). Returns (pinned_names, used_bytes).
    """
    ordered = sorted(objects, key=lambda o: (-float(o[2]), float(o[1]), str(o[0])))
    used = 0
    pinned = []
    for name, size_b, _ in ordered:
        if used + size_b <= budget_bytes:
            pinned.append(name)
            used += size_b
    return pinned, used


def two_tier_break_even(r_cpu_gbs=18.6, r_vram_gbs=168.0):
    """Theorem 1 (Paper 90): break-even tail fallback rate p* = R_CPU / R_VRAM."""
    if r_vram_gbs <= 0:
        return 0.0
    return r_cpu_gbs / r_vram_gbs


def fsm_deterministic_split(call_text):
    """Paper 95: returns (deterministic_chars, semantic_chars) for a JSON/qwen3_native tool call."""
    m_name = re.search(r'"name"\s*:\s*"([^"]*)"', call_text)
    name_len = len(m_name.group(1)) if m_name else 0
    val_len = 0
    if '"arguments"' in call_text:
        args_part = call_text.split('"arguments"', 1)[1]
        for v in re.findall(r':\s*("[^"]*"|-?\d+(?:\.\d+)?|true|false|null)', args_part):
            val_len += len(v[1:-1]) if v.startswith('"') else len(v)
    sem = name_len + val_len
    return max(0, len(call_text) - sem), sem
