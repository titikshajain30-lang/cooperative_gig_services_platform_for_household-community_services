"""
Cooperative Gig Services Platform for Household & Community Services
AOA Project - algorithms: Greedy, Hungarian, Dijkstra, Heap Top-K, Weighted Interval DP
Run:  python gig_platform.py
"""
import bisect
import heapq
import random
import time


# ---------- Module 1: Greedy matching  O(n*m) ----------
def greedy_matching(cost):
    """cost[i][j] = cost of giving job i to worker j (n jobs, m workers, n <= m)."""
    n, m = len(cost), len(cost[0])
    taken = [False] * m
    assign, total = [], 0
    for i in range(n):
        best_j, best_c = -1, float('inf')
        for j in range(m):
            if not taken[j] and cost[i][j] < best_c:
                best_j, best_c = j, cost[i][j]
        taken[best_j] = True
        assign.append(best_j)
        total += best_c
    return assign, total


# ---------- Module 2: Hungarian algorithm  O(n^2 * m) ----------
def hungarian(a):
    """Min-cost assignment. a is n x m with n <= m. Returns (assignment, total_cost)."""
    n, m = len(a), len(a[0])
    INF = float('inf')
    u = [0] * (n + 1)
    v = [0] * (m + 1)
    p = [0] * (m + 1)
    way = [0] * (m + 1)
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = [INF] * (m + 1)
        used = [False] * (m + 1)
        while True:
            used[j0] = True
            i0, delta, j1 = p[j0], INF, 0
            for j in range(1, m + 1):
                if not used[j]:
                    cur = a[i0 - 1][j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j], way[j] = cur, j0
                    if minv[j] < delta:
                        delta, j1 = minv[j], j
            for j in range(m + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    assign = [0] * n
    for j in range(1, m + 1):
        if p[j]:
            assign[p[j] - 1] = j - 1
    return assign, sum(a[i][assign[i]] for i in range(n))


# ---------- Module 3: Dijkstra  O((V+E) log V) ----------
def dijkstra(graph, src):
    """graph: dict node -> list of (neighbour, weight)."""
    dist = {u: float('inf') for u in graph}
    dist[src] = 0
    pq = [(0, src)]
    while pq:
        d, u = heapq.heappop(pq)
        if d > dist[u]:
            continue
        for v, w in graph[u]:
            if d + w < dist[v]:
                dist[v] = d + w
                heapq.heappush(pq, (dist[v], v))
    return dist


# ---------- Module 4: Top-K providers (min-heap)  O(n log k) ----------
def top_k_providers(providers, k):
    """providers: list of (rating, name)."""
    heap = []
    for item in providers:
        if len(heap) < k:
            heapq.heappush(heap, item)
        elif item > heap[0]:
            heapq.heapreplace(heap, item)
    return sorted(heap, reverse=True)


# ---------- Module 5: Weighted interval scheduling (DP)  O(n log n) ----------
def best_schedule(jobs):
    """jobs: list of (start, end, pay). Returns (max_pay, chosen_jobs)."""
    jobs = sorted(jobs, key=lambda x: x[1])
    ends = [j[1] for j in jobs]
    n = len(jobs)
    dp = [0] * (n + 1)
    for i in range(1, n + 1):
        s, e, w = jobs[i - 1]
        k = bisect.bisect_right(ends, s, 0, i - 1)
        dp[i] = max(dp[i - 1], dp[k] + w)
    chosen, i = [], n
    while i > 0:
        s, e, w = jobs[i - 1]
        k = bisect.bisect_right(ends, s, 0, i - 1)
        if dp[k] + w > dp[i - 1]:
            chosen.append(jobs[i - 1])
            i = k
        else:
            i -= 1
    return dp[n], chosen[::-1]


# ---------- Module 6: Cooperative profit sharing  O(w) ----------
def share_profit(surplus, contributions):
    total = sum(contributions.values())
    return {w: round(surplus * c / total, 2) for w, c in contributions.items()}


# ---------- Demo + benchmark ----------
def demo():
    print("=== Module 3: Dijkstra (travel minutes from Hub) ===")
    city = {
        'Hub':    [('Market', 5), ('School', 9)],
        'Market': [('Hub', 5), ('Temple', 4), ('School', 3)],
        'School': [('Hub', 9), ('Market', 3), ('Temple', 6)],
        'Temple': [('Market', 4), ('School', 6)],
    }
    print(dijkstra(city, 'Hub'))

    print("\n=== Modules 1 & 2: Greedy vs Hungarian ===")
    cost = [[9, 2, 7], [3, 6, 3], [5, 8, 1]]
    print("3x3 matrix  Greedy   :", greedy_matching(cost))
    print("3x3 matrix  Hungarian:", hungarian(cost))
    bad = [[1, 2], [2, 100]]          # counter-example where greedy fails
    print("Counter-example Greedy   :", greedy_matching(bad), "(cost 101)")
    print("Counter-example Hungarian:", hungarian(bad), "(cost 4)")

    print("\n=== Module 4: Top-3 providers ===")
    providers = [(4.8, 'Asha'), (4.1, 'Ravi'), (4.9, 'Meena'),
                 (3.9, 'Kiran'), (4.6, 'Suresh')]
    print(top_k_providers(providers, 3))

    print("\n=== Module 5: Best schedule for a worker ===")
    jobs = [(9, 11, 300), (10, 13, 500), (11, 14, 450), (13, 16, 400)]
    print(best_schedule(jobs))

    print("\n=== Module 6: Profit sharing of Rs. 10000 ===")
    print(share_profit(10000, {'Asha': 40, 'Ravi': 25, 'Meena': 35}))


def benchmark():
    print("\n=== Benchmark: Greedy vs Hungarian (random costs 1-100) ===")
    print(f"{'n':<6}{'greedy_cost':<13}{'hung_cost':<11}{'greedy_ms':<11}{'hung_ms':<10}")
    random.seed(42)
    for n in (50, 100, 200, 400):
        c = [[random.randint(1, 100) for _ in range(n)] for _ in range(n)]
        t = time.perf_counter(); _, gc = greedy_matching(c); tg = (time.perf_counter() - t) * 1000
        t = time.perf_counter(); _, hc = hungarian(c);       th = (time.perf_counter() - t) * 1000
        print(f"{n:<6}{gc:<13}{hc:<11}{tg:<11.2f}{th:<10.2f}")


if __name__ == '__main__':
    demo()
    benchmark()
