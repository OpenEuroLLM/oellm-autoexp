from textstats import average_word_length, ngrams, sentence_count, tokenize, top_words, word_counts


def raises(exc, fn, *args, **kw):
    try:
        fn(*args, **kw)
    except exc:
        return True
    return False


def test_tokenize_apostrophes_digits():
    """tokenize keeps apostrophes and digits: "It's 42 o'clock" -> ["it's", "42", "o'clock"]."""
    assert tokenize("It's 42 o'clock") == ["it's", "42", "o'clock"]


def test_tokenize_keep_case():
    """tokenize(text, keep_case=True) keeps the original case: "Hi There" -> ["Hi", "There"]."""
    assert tokenize("Hi There", keep_case=True) == ["Hi", "There"]


def test_word_counts_stopwords_case_insensitive():
    """word_counts drops stopwords given in any case: stopwords=["The"] removes "the"."""
    c = word_counts("The cat and the hat", stopwords=["The", "AND"])
    assert c == {"cat": 1, "hat": 1}


def test_top_words_tie_alphabetical():
    """top_words breaks ties alphabetically: "b a c" with k=2 -> [("a", 1), ("b", 1)]."""
    assert top_words("b a c", k=2) == [("a", 1), ("b", 1)]


def test_top_words_k_zero():
    """top_words with k=0 returns []."""
    assert top_words("a a b", k=0) == []


def test_top_words_k_larger_than_vocab():
    """top_words with k larger than the vocabulary returns every word."""
    assert top_words("x y x", k=10) == [("x", 2), ("y", 1)]


def test_sentence_runs():
    """sentence_count counts "Wait?! Really... Yes." as 3 sentences."""
    assert sentence_count("Wait?! Really... Yes.") == 3


def test_sentence_no_terminator():
    """sentence_count counts trailing text without a terminator as a sentence: "Hi. There" -> 2."""
    assert sentence_count("Hi. There") == 2


def test_sentence_empty():
    """sentence_count("") is 0 and sentence_count("   ") is 0."""
    assert sentence_count("") == 0 and sentence_count("   ") == 0


def test_average_word_length():
    """average_word_length("ab abcd") is 3.0."""
    assert average_word_length("ab abcd") == 3.0


def test_average_word_length_empty():
    """average_word_length of text without words is 0.0."""
    assert average_word_length("!!! ...") == 0.0


def test_bigrams():
    """ngrams("a b c", 2) is [("a", "b"), ("b", "c")]."""
    assert ngrams("a b c", 2) == [("a", "b"), ("b", "c")]


def test_ngrams_too_long():
    """ngrams returns [] when n is larger than the number of words."""
    assert ngrams("a b", 3) == []


def test_unigrams_and_invalid_n():
    """ngrams(text, 1) gives one 1-tuple per word; n=0 raises ValueError."""
    assert ngrams("x y", 1) == [("x",), ("y",)]
    assert raises(ValueError, ngrams, "x", 0)
