"""Fastest multi-source shortest paths for up to 32 road networks.

One Dijkstra run per map, seeded with every hub at distance 0, answers
the reachable count and the sum of nearest-hub distances.  Roads are
stored as packed integers (weight << 13) | target in per-node lists and
heap entries as packed integers (distance << 13) | node, so a heap push
for a relaxed road is just the packed road plus (distance << 13), and
the hot loops touch plain ints instead of tuples.  Maps whose longest
road is tiny use Dial's circular buckets instead of a heap; tiny dense
maps first collapse parallel roads to the cheapest road per ordered
pair.  Answers are read from /input/<id>.in and written to
/output/<id>.out.

Parsing dominates the run time, so every integer is parsed in one C
pass: the input format is exact (decimal integers separated by single
spaces and line feeds), so translating both separators to commas and
wrapping the text in brackets yields a JSON array of integers, which
the standard library's C JSON scanner (_json.make_scanner) parses
about twice as fast as split() plus int().  If _json is unavailable
the same code falls back to list(map(int, data.split())).
"""

from _heapq import heapify, heappop, heappush
from os import listdir

try:
    from _json import make_scanner as _make_scanner

    class _ScanContext:
        object_hook = None
        object_pairs_hook = None
        parse_int = int
        parse_float = float
        parse_constant = None
        strict = False
        memo = {}

    _scan = _make_scanner(_ScanContext())
    _SEPARATORS = str.maketrans(" \n", ",,")
except ImportError:  # pragma: no cover - _json ships with CPython
    _scan = None


def _parse(data):
    """Return every integer in the input file as a list of ints."""
    if _scan is not None:
        text = data.decode("ascii").translate(_SEPARATORS)
        if text.endswith(","):
            text = text[:-1]
        return _scan("[" + text + "]", 0)[0]
    return list(map(int, data.split()))


def solve(data):
    """Return the answer text for one whole input file's bytes."""
    a = _parse(data)
    p = 1
    out = []
    append = out.append
    push = heappush
    pop = heappop
    for _ in range(a[0]):
        n = a[p]
        m = a[p + 1]
        s = a[p + 2]
        p += 3
        hubs = a[p:p + s]
        p += s
        if m == 0:
            append(f"{s} 0")
            continue
        if s == n:
            p += 3 * m
            append(f"{n} 0")
            continue
        end = p + 3 * m
        us = a[p:end:3]
        vs = a[p + 1:end:3]
        ws = a[p + 2:end:3]
        p = end
        # The longest road only matters for choosing Dial's buckets.
        # A strided sample almost always rules Dial out on maps with
        # long roads, sparing a full max() scan over every weight;
        # when the sample passes, the exact maximum is computed.
        if max(ws[::997]) > 15:
            maxw = 16
        else:
            maxw = max(ws)
        adj = [[] for _ in range(n)]
        if n <= 64 and m > n * n:
            # Dense tiny map: keep only the cheapest parallel road for
            # each ordered pair, then expand the matrix into adjacency.
            mat = [1000001] * (n * n)
            for u, v, w in zip(us, vs, ws):
                i = u * n + v
                if w < mat[i]:
                    mat[i] = w
            for u in range(n):
                au_append = adj[u].append
                for v, w in enumerate(mat[u * n:(u + 1) * n]):
                    if w <= 1000000:
                        au_append((w << 13) | v)
        else:
            for u, v, w in zip(us, vs, ws):
                adj[u].append((w << 13) | v)
        dist = [1099511627776] * n  # 2**40, above any real distance
        for h in hubs:
            dist[h] = 0
        count = 0
        total = 0
        if maxw == 0:
            # Every road is free: plain reachability, all distances 0.
            count = s
            stack = hubs[:]
            while stack:
                u = stack.pop()
                for e in adj[u]:
                    v = e & 8191
                    if dist[v]:
                        dist[v] = 0
                        count += 1
                        stack.append(v)
            append(f"{count} 0")
            continue
        if maxw <= 7 or (maxw <= 15 and m >= 2 * n):
            # Dial's algorithm: circular buckets, one per distance
            # modulo maxw + 1; pending distances always lie within
            # [cur, cur + maxw], so no bucket ever holds two levels.
            # The m >= 2n guard keeps sparse maps (few nodes per
            # distance level, long empty-bucket scans) on the heap.
            size = maxw + 1
            buckets = [[] for _ in range(size)]
            buckets[0].extend(hubs)
            pending = s
            cur = 0
            idx = 0
            while pending:
                bucket = buckets[idx]
                if not bucket:
                    cur += 1
                    idx += 1
                    if idx == size:
                        idx = 0
                    continue
                u = bucket.pop()
                pending -= 1
                if dist[u] != cur:
                    continue
                count += 1
                total += cur
                if count == n:
                    break
                for e in adj[u]:
                    w = e >> 13
                    v = e & 8191
                    nd = cur + w
                    if nd < dist[v]:
                        dist[v] = nd
                        j = idx + w
                        if j >= size:
                            j -= size
                        buckets[j].append(v)
                        pending += 1
            append(f"{count} {total}")
            continue
        heap = hubs[:]
        heapify(heap)
        while heap:
            entry = pop(heap)
            u = entry & 8191
            d = entry >> 13
            if d != dist[u]:
                continue
            count += 1
            total += d
            if count == n:
                break
            dshift = entry & ~8191  # d << 13
            for e in adj[u]:
                v = e & 8191
                nd = d + (e >> 13)
                if nd < dist[v]:
                    dist[v] = nd
                    # e is (w << 13) | v, so e + (d << 13) is the
                    # packed heap entry ((d + w) << 13) | v.
                    push(heap, e + dshift)
        append(f"{count} {total}")
    return "\n".join(out) + "\n"


def main():
    for name in listdir("/input"):
        if name.endswith(".in"):
            with open("/input/" + name, "rb") as f:
                data = f.read()
            with open("/output/" + name[:-3] + ".out", "wb") as f:
                f.write(solve(data).encode())
            return


if __name__ == "__main__":
    main()
