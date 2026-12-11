from graphkit import CycleError, components, from_edges, has_path, shortest_path, topological_sort


def raises(exc, fn, *args):
    try:
        fn(*args)
    except exc:
        return True
    return False


def test_from_edges_directed_and_isolated():
    """from_edges(directed=True) adds edges one way; (u, None) adds an isolated node."""
    g = from_edges([(1, 2), (3, None)], directed=True)
    assert g == {1: [2], 2: [], 3: []}


def test_shortest_path_same_node():
    """shortest_path(g, x, x) is [x]."""
    g = from_edges([(1, 2)])
    assert shortest_path(g, 1, 1) == [1]


def test_shortest_path_longer_chain():
    """shortest_path finds the 3-edge path 1-2-3-4 in a chain."""
    g = from_edges([(1, 2), (2, 3), (3, 4)])
    assert shortest_path(g, 1, 4) == [1, 2, 3, 4]


def test_shortest_path_prefers_fewest_edges():
    """shortest_path takes the 2-edge route 1-5-4 instead of the 3-edge route 1-2-3-4."""
    g = from_edges([(1, 2), (2, 3), (3, 4), (1, 5), (5, 4)])
    assert shortest_path(g, 1, 4) == [1, 5, 4]


def test_shortest_path_unreachable_and_unknown():
    """shortest_path returns None for unreachable or unknown nodes."""
    g = from_edges([(1, 2), (3, 4)])
    assert shortest_path(g, 1, 4) is None
    assert shortest_path(g, 1, 99) is None


def test_shortest_path_directed():
    """In a directed graph the path follows edge directions only."""
    g = from_edges([(1, 2), (2, 3)], directed=True)
    assert shortest_path(g, 1, 3) == [1, 2, 3]
    assert shortest_path(g, 3, 1) is None


def test_has_path():
    """has_path is True for connected nodes and False otherwise."""
    g = from_edges([("a", "b"), ("c", None)])
    assert has_path(g, "a", "b") and not has_path(g, "a", "c")


def test_components():
    """components lists sorted components ordered by their smallest node, isolated nodes included."""
    g = from_edges([(5, 6), (1, 2), (2, 3), (9, None)])
    assert components(g) == [[1, 2, 3], [5, 6], [9]]


def test_components_empty():
    """components of an empty graph is []."""
    assert components({}) == []


def test_topological_smallest_first():
    """topological_sort picks the smallest available node first: edges 3->1, 2->1 give [2, 3, 1]."""
    g = from_edges([(3, 1), (2, 1)], directed=True)
    assert topological_sort(g) == [2, 3, 1]


def test_topological_diamond():
    """topological_sort of the diamond a->b, a->c, b->d, c->d is [a, b, c, d]."""
    g = from_edges([("a", "b"), ("a", "c"), ("b", "d"), ("c", "d")], directed=True)
    assert topological_sort(g) == ["a", "b", "c", "d"]


def test_topological_cycle():
    """topological_sort raises CycleError for 1->2->3->1."""
    g = from_edges([(1, 2), (2, 3), (3, 1)], directed=True)
    assert raises(CycleError, topological_sort, g)


def test_topological_self_loop():
    """A self loop is a cycle."""
    g = from_edges([(1, 1)], directed=True)
    assert raises(CycleError, topological_sort, g)
