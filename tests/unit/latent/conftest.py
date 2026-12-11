import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""  # CPU tests: never touch a (shared, busy) local GPU

import json

import pytest
import torch

QUESTIONS = [
    ("Tom has 3 apples and buys 4 more. How many apples?", ["<<3+4=7>>"], "7"),
    ("A box holds 6 pens. How many pens in 5 boxes?", ["<<6*5=30>>"], "30"),
    ("Sara had 20 dollars, spent 8, then earned 5. How much now?", ["<<20-8=12>>", "<<12+5=17>>"], "17"),
    ("There are 9 cats, each with 4 legs, plus 2 birds with 2 legs. Legs?", ["<<9*4=36>>", "<<2*2=4>>", "<<36+4=40>>"], "40"),
]


@pytest.fixture(scope="session")
def tiny_dir(tmp_path_factory):
    """A tiny random Llama + a byte-level BPE tokenizer trained on the toy problems, saved as an HF dir."""
    from tokenizers import ByteLevelBPETokenizer
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    d = tmp_path_factory.mktemp("tiny_llama")
    corpus = [q + "\n" + " ".join(s) + "\nThe final answer is \\boxed{" + a + "}" for q, s, a in QUESTIONS] * 5
    corpus += ["0123456789 +-*/=<>{}.,$ \\boxed"]
    bpe = ByteLevelBPETokenizer()
    bpe.train_from_iterator(corpus, vocab_size=300, min_frequency=1, special_tokens=["<s>", "</s>"])
    tok = PreTrainedTokenizerFast(tokenizer_object=bpe._tokenizer, bos_token="<s>", eos_token="</s>")
    tok.save_pretrained(d)
    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=512,
                      bos_token_id=tok.bos_token_id, eos_token_id=tok.eos_token_id, tie_word_embeddings=True)
    LlamaForCausalLM(cfg).save_pretrained(d)
    return d


@pytest.fixture(scope="session")
def data_dir(tmp_path_factory):
    import pandas as pd

    d = tmp_path_factory.mktemp("latent_data")
    rows = [{"question": q, "steps": s, "answer": a} for q, s, a in QUESTIONS]
    for split, n in (("train", 8), ("validation", 1), ("test", 1)):
        pd.DataFrame((rows * n)[: max(4, 4 * n)]).to_parquet(d / f"gsm8k_aug_{split}.parquet")
    with open(d / "gsm_hard.jsonl", "w") as f:
        for q, _, a in QUESTIONS:
            f.write(json.dumps({"input": q, "code": "", "target": float(a)}) + "\n")
    return d
