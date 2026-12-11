from textstats import sentence_count, tokenize, top_words


def test_tokenize():
    assert tokenize("Hello, World!") == ["hello", "world"]


def test_top_words():
    assert top_words("a b b c c c", k=2) == [("c", 3), ("b", 2)]


def test_sentences():
    assert sentence_count("One. Two!") == 2
