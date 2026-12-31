// embdlogits MODEL JOBS..   a job is IDS,HEARD,FROM,OUT: scores of llama.cpp for a prompt with a recording in it. Ids from 2^31 on stand for the rows of HEARD
// (float32, as `pyroclast hear --out` or hear.py wrote them), one after another; a row of scores is written for every position from FROM on.
#include "llama.h"
#include <cstdio>
#include <fstream>
#include <iterator>
#include <sstream>
#include <string>
#include <vector>
int main(int c, char ** a) {
    if (c < 3) return 1;
    llama_backend_init();
    auto mp = llama_model_default_params(); mp.n_gpu_layers = 0;
    llama_model * m = llama_model_load_from_file(a[1], mp); if (!m) return 2;
    auto cp = llama_context_default_params(); cp.n_ctx = 4096; cp.n_batch = cp.n_ubatch = 2048; cp.n_threads = cp.n_threads_batch = 8;
    int V = llama_vocab_n_tokens(llama_model_get_vocab(m)), H = llama_model_n_embd(m);
    for (int j = 2; j < c; j++) {
        std::stringstream s(a[j]); std::string f, heard, from, out; getline(s, f, ','); getline(s, heard, ','); getline(s, from, ','); getline(s, out, ',');
        llama_context * x = llama_init_from_model(m, cp); if (!x) return 3;
        std::vector<long long> ids; { std::ifstream i(f); long long v; while (i >> v) ids.push_back(v); }
        std::ifstream e(heard, std::ios::binary); std::vector<char> raw((std::istreambuf_iterator<char>(e)), {}); const float * rows = (const float *) raw.data();
        size_t have = raw.size() / 4 / H, row = 0; FILE * o = fopen(out.c_str(), "wb");
        for (size_t i = 0; i < ids.size();) {
            bool emb = ids[i] >> 31; size_t n = 0; while (i + n < ids.size() && (bool) (ids[i + n] >> 31) == emb && n < 2048) n++;
            std::vector<llama_token> t(n); std::vector<llama_pos> p(n * 4, 0); std::vector<int32_t> k(n, 1); std::vector<llama_seq_id> zero(1, 0); std::vector<llama_seq_id *> q(n, zero.data()); std::vector<int8_t> l(n);
            for (size_t z = 0; z < n; z++) { t[z] = emb ? 0 : (llama_token) ids[i + z]; for (int d = 0; d < (emb ? 3 : 1); d++) p[d * n + z] = (llama_pos) (i + z); l[z] = i + z >= (size_t) atoi(from.c_str()); }
            llama_batch b{}; b.n_tokens = (int32_t) n; b.token = emb ? nullptr : t.data(); b.embd = emb ? (float *) rows + row * H : nullptr; b.pos = p.data(); b.n_seq_id = k.data(); b.seq_id = q.data(); b.logits = l.data();
            if (emb) { row += n; if (row > have) { fprintf(stderr, "too few rows\n"); return 4; } }
            if (llama_decode(x, b)) return 5;
            for (size_t z = 0; z < n; z++) if (l[z]) fwrite(llama_get_logits_ith(x, (int) z), 4, V, o);
            i += n;
        }
        fclose(o); printf("%s: %zu tokens, %zu heard of %zu\n", out.c_str(), ids.size(), row, have); fflush(stdout); llama_free(x);
    }
    _Exit(0);
}
