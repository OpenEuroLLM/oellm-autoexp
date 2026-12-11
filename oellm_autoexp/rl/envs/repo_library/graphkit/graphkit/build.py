"""Graph construction."""


class CycleError(ValueError):
    """Raised by topological_sort for graphs with a cycle."""


def from_edges(edges, directed=False):
    """Adjacency dict {node: sorted list of neighbours} from (u, v) pairs; isolated nodes can be
    given as (u, None)."""
    adj = {}
    for u, v in edges:
        adj.setdefault(u, set())
        if v is None:
            continue
        adj.setdefault(v, set())
        adj[u].add(v)
        if not directed:
            adj[v].add(u)
    return {node: sorted(nbrs) for node, nbrs in adj.items()}
