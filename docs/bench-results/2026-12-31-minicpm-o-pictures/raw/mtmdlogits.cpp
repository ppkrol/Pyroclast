// mtmdlogits MODEL MMPROJ PICTURE PROMPT-FILE CONTINUATION-IDS OUT [seen-out]: scores after the prompt and after each token of the continuation
#include "llama.h"
#include "mtmd.h"
#include "mtmd-helper.h"
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
int main(int c, char ** a) {
    if (c < 7) return 1;
    llama_backend_init();
    auto mp = llama_model_default_params(); mp.n_gpu_layers = 0;
    llama_model_kv_override o[2] = {}; o[0].tag = LLAMA_KV_OVERRIDE_TYPE_STR; snprintf(o[0].key, sizeof o[0].key, "qwen35moe.rope.section_order"); snprintf(o[0].val_str, sizeof o[0].val_str, "zyxt"); mp.kv_overrides = o;
    llama_model * m = llama_model_load_from_file(a[1], mp);
    auto cp = llama_context_default_params(); cp.n_ctx = 4096; cp.n_batch = 2048; cp.n_ubatch = 2048; cp.n_threads = cp.n_threads_batch = 8;
    llama_context * x = llama_init_from_model(m, cp);
    auto p = mtmd_context_params_default(); p.use_gpu = false; p.n_threads = 8;
    mtmd_context * v = mtmd_init_from_file(a[2], m, p);
    if (!x || !v) return 2;
    std::ifstream f(a[4], std::ios::binary); std::stringstream s; s << f.rdbuf(); std::string text = s.str();
    mtmd_helper_init_opt io{}; auto w = mtmd_helper_bitmap_init_from_file(v, a[3], false, io);
    mtmd_bitmap * b = w.bitmap;
    if (!b) return 3;
    mtmd_input_text t{}; t.text = text.c_str(); t.text_len = text.size(); t.add_special = false; t.parse_special = true;
    mtmd_input_chunks * ch = mtmd_input_chunks_init(); const mtmd_bitmap * bs[] = {b};
    if (mtmd_tokenize(v, ch, &t, bs, 1)) return 4;
    printf("tokens %zu, positions %d\n", mtmd_helper_get_n_tokens(ch), (int) mtmd_helper_get_n_pos(ch));
    llama_pos past = 0;
    if (mtmd_helper_eval_chunks(v, x, ch, 0, 0, 2048, true, &past)) return 5;
    int n = llama_vocab_n_tokens(llama_model_get_vocab(m)); FILE * out = fopen(a[6], "wb");
    fwrite(llama_get_logits_ith(x, -1), 4, n, out);
    std::ifstream g(a[5]); llama_token id; int k = 1;
    while (g >> id) {
        llama_batch q = llama_batch_init(1, 0, 1); q.n_tokens = 1; q.token[0] = id; q.pos[0] = past++; q.n_seq_id[0] = 1; q.seq_id[0][0] = 0; q.logits[0] = 1;
        if (llama_decode(x, q)) return 6;
        fwrite(llama_get_logits_ith(x, -1), 4, n, out); llama_batch_free(q); k++;
    }
    fclose(out); printf("rows %d\n", k); fflush(stdout); _Exit(0);
}
