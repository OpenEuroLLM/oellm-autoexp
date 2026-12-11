"""Toy encodings."""


def caesar(text, shift):
    """Shift letters (keeping case); other characters unchanged."""
    out = []
    for ch in text:
        if "a" <= ch <= "z":
            out.append(chr((ord(ch) - ord("a") + shift) % 26 + ord("a")))
        elif "A" <= ch <= "Z":
            out.append(chr((ord(ch) - ord("A") + shift) % 26 + ord("A")))
        else:
            out.append(ch)
    return "".join(out)


def rle_encode(text):
    """'aaab' -> 'a3b1'."""
    if not text:
        return ""
    out = []
    current, count = text[0], 1
    for ch in text[1:]:
        if ch == current:
            count += 1
        else:
            out.append(f"{current}{count}")
            current, count = ch, 1
    out.append(f"{current}{count}")
    return "".join(out)


def rle_decode(code):
    """Inverse of rle_encode (counts may have several digits)."""
    out, i = [], 0
    while i < len(code):
        ch = code[i]
        j = i + 1
        while j < len(code) and code[j].isdigit():
            j += 1
        if j == i + 1:
            raise ValueError(f"missing count after {ch!r}")
        out.append(ch * int(code[i + 1:j]))
        i = j
    return "".join(out)
