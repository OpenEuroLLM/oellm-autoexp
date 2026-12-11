"""Traversals."""

from collections import deque

from .build import CycleError


def shortest_path(adj, start, goal):
    """Fewest-edges path from start to goal as a list of nodes, or None. Neighbours are visited
    in adjacency order, so ties go to the first-listed neighbour."""
    if start not in adj or goal not in adj:
        return None
    previous = {start: None}
    queue = deque([start])
    while queue:
        node = queue.popleft()
        if node == goal:
            path = []
            while node is not None:
                path.append(node)
                node = previous[node]
            return path[::-1]
        for nbr in adj[node]:
            if nbr not in previous:
                previous[nbr] = node
                queue.append(nbr)
    return None


def has_path(adj, start, goal):
    return shortest_path(adj, start, goal) is not None


def components(adj):
    """Connected components of an undirected graph: sorted lists, ordered by smallest node."""
    seen, result = set(), []
    for node in sorted(adj):
        if node in seen:
            continue
        stack, comp = [node], []
        seen.add(node)
        while stack:
            cur = stack.pop()
            comp.append(cur)
            for nbr in adj[cur]:
                if nbr not in seen:
                    seen.add(nbr)
                    stack.append(nbr)
        result.append(sorted(comp))
    return result


def topological_sort(adj):
    """Kahn's algorithm on a directed graph; smallest available node first. Raises CycleError."""
    indegree = {node: 0 for node in adj}
    for node in adj:
        for nbr in adj[node]:
            indegree[nbr] += 1
    ready = sorted(node for node, deg in indegree.items() if deg == 0)
    order = []
    while ready:
        node = ready.pop(0)
        order.append(node)
        for nbr in adj[node]:
            indegree[nbr] -= 1
            if indegree[nbr] == 0:
                ready.append(nbr)
        ready.sort()
    if len(order) != len(adj):
        raise CycleError("graph has a cycle")
    return order
