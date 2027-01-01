"""Unweighted union-find decoder (Delfosse and Nickerson) with peeling."""
import numpy as np


class UnionFindDecoder:
    def __init__(self, matching):
        self.boundary = matching.num_nodes  # one virtual node for all boundary edges
        self.n_obs = matching.num_fault_ids
        self.edges = []
        self.incident = [[] for _ in range(self.boundary + 1)]
        for u, v, data in matching.edges():
            # a matching built from a check matrix lists its boundary as real nodes
            u, v = (self.boundary if x is None or x in matching.boundary else x for x in (u, v))
            mask = sum(1 << i for i in data["fault_ids"])
            for node in (u, v):
                self.incident[node].append(len(self.edges))
            self.edges.append((u, v, mask))

    def decode(self, syndrome):
        defects = {int(i) for i in np.flatnonzero(syndrome)}
        parent, members, growth = {}, {}, {}

        def find(x):
            if x not in parent:
                parent[x], members[x] = x, [x]
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def is_odd(root):
            nodes = members[root]
            return self.boundary not in nodes and sum(n in defects for n in nodes) % 2 == 1

        # grow odd clusters by half an edge until each is even or reaches the boundary
        while True:
            odd = [r for r in {find(d) for d in defects} if is_odd(r)]
            if not odd:
                break
            full = []
            for root in odd:
                for node in members[root]:
                    for e in self.incident[node]:
                        if growth.get(e, 0) < 2:
                            growth[e] = growth.get(e, 0) + 1
                            if growth[e] == 2:
                                full.append(e)
            if not any(self.incident[n] for r in odd for n in members[r]):
                raise ValueError("syndrome cannot be matched on this graph")
            for e in full:
                a, b = find(self.edges[e][0]), find(self.edges[e][1])
                if a != b:
                    parent[b] = a
                    members[a] += members.pop(b)

        # peel a spanning forest of the grown edges, rooted at the boundary first
        visited, order = set(), []
        for start in [self.boundary, *defects]:
            if start in visited:
                continue
            visited.add(start)
            queue = [start]
            for node in queue:
                for e in self.incident[node]:
                    if growth.get(e, 0) == 2:
                        u, v, mask = self.edges[e]
                        other = v if node == u else u
                        if other not in visited:
                            visited.add(other)
                            queue.append(other)
                            order.append((other, node, mask))
        flips, correction = set(defects), 0
        for child, up, mask in reversed(order):
            if child in flips:
                flips ^= {child, up}
                correction ^= mask
        return np.array([(correction >> i) & 1 for i in range(self.n_obs)], dtype=np.uint8)

    def decode_batch(self, syndromes):
        return np.array([self.decode(s) for s in syndromes])
