from graphkit import from_edges, shortest_path, topological_sort


def test_from_edges():
    assert from_edges([(1, 2), (2, 3)]) == {1: [2], 2: [1, 3], 3: [2]}


def test_shortest_path():
    g = from_edges([("a", "b"), ("b", "c"), ("a", "c")])
    assert shortest_path(g, "a", "c") == ["a", "c"]


def test_topo():
    g = from_edges([(1, 2), (2, 3)], directed=True)
    assert topological_sort(g) == [1, 2, 3]
