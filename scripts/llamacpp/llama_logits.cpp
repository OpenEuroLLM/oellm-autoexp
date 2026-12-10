// Dump llama.cpp logits for a token sequence (prefill in chunks of n_ubatch tokens) and a greedy continuation.
//
//   llama_logits <model.gguf> <tokens.txt> <out.bin> [n_chunk=512] [n_gen=0] [n_threads=8] [kv_type=f32]
//
// tokens.txt: whitespace-separated token ids. out.bin: int32 n_prompt, n_gen, n_vocab; float32 logits
// [(n_prompt + n_gen) x n_vocab] (row t = the logits after token t; generated rows after the prompt rows);
// int32 generated tokens [n_gen]. Built by scripts/llamacpp/build.sh against the fork's libllama.
#include "llama.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

int main(int argc, char ** argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: %s model.gguf tokens.txt out.bin [n_chunk] [n_gen] [n_threads] [kv_type]\n", argv[0]);
        return 1;
    }
    const int n_chunk   = argc > 4 ? atoi(argv[4]) : 512;
    const int n_gen     = argc > 5 ? atoi(argv[5]) : 0;
    const int n_threads = argc > 6 ? atoi(argv[6]) : 8;
    const std::string kv = argc > 7 ? argv[7] : "f32";

    std::vector<llama_token> toks;
    {
        std::ifstream f(argv[2]);
        long t;
        while (f >> t) {
            toks.push_back((llama_token) t);
        }
    }
    const int n_prompt = (int) toks.size();

    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = getenv("LLAMA_NGL") ? atoi(getenv("LLAMA_NGL")) : 0;
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) {
        return 1;
    }
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx           = n_prompt + n_gen + 64;
    cp.n_batch         = n_chunk;
    cp.n_ubatch        = n_chunk;
    cp.n_seq_max       = 1;
    cp.n_threads       = n_threads;
    cp.n_threads_batch = n_threads;
    cp.flash_attn_type = getenv("LLAMA_FA") ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cp.type_k = cp.type_v = kv == "f16" ? GGML_TYPE_F16 : kv == "q8_0" ? GGML_TYPE_Q8_0 : GGML_TYPE_F32;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) {
        return 1;
    }

    std::vector<float> logits;
    logits.reserve((size_t) (n_prompt + n_gen) * n_vocab);
    std::vector<int32_t> gen;

    llama_batch batch = llama_batch_init(n_chunk, 0, 1);
    auto run = [&](const llama_token * t, int n, int pos0) {
        batch.n_tokens = n;
        for (int i = 0; i < n; ++i) {
            batch.token[i]     = t[i];
            batch.pos[i]       = pos0 + i;
            batch.n_seq_id[i]  = 1;
            batch.seq_id[i][0] = 0;
            batch.logits[i]    = 1;
        }
        if (llama_decode(ctx, batch) != 0) {
            fprintf(stderr, "llama_decode failed\n");
            exit(1);
        }
        for (int i = 0; i < n; ++i) {
            const float * l = llama_get_logits_ith(ctx, i);
            logits.insert(logits.end(), l, l + n_vocab);
        }
    };

    for (int p = 0; p < n_prompt; p += n_chunk) {
        run(toks.data() + p, std::min(n_chunk, n_prompt - p), p);
    }
    for (int g = 0; g < n_gen; ++g) {
        const float * l = logits.data() + logits.size() - n_vocab;
        llama_token best = 0;
        for (int v = 1; v < n_vocab; ++v) {
            if (l[v] > l[best]) {
                best = v;
            }
        }
        gen.push_back(best);
        run(&best, 1, n_prompt + g);
    }

    FILE * f = fopen(argv[3], "wb");
    const int32_t hdr[3] = { n_prompt, n_gen, n_vocab };
    fwrite(hdr, sizeof(int32_t), 3, f);
    fwrite(logits.data(), sizeof(float), logits.size(), f);
    fwrite(gen.data(), sizeof(int32_t), gen.size(), f);
    fclose(f);

    llama_batch_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
