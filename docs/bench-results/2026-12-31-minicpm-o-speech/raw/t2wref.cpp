// Runs the authors' Token2Wav (llama.cpp-omni, on the processor) over the windows in a file and keeps what comes out of each network.
// t2wref MODELS DIR deploy|crop: DIR/tokens.i32 (count, final, tokens ... per window), DIR/noise.f32 (80 x T per window, one after the other),
// DIR/source.f32 (9 x samples) -> DIR/ref-mel.f32, DIR/ref-pcm.f32, DIR/ref-snap-N-*.f32
#include "token2wav-impl.h"
#include <cstdio>
#include <fstream>
using namespace omni::flow;
template<class T> std::vector<T> rd(const std::string & p) { std::ifstream f(p, std::ios::binary | std::ios::ate); if (!f) { printf("no %s\n", p.c_str()); exit(1); } std::vector<T> v(size_t(f.tellg()) / sizeof(T)); f.seekg(0); f.read((char *) v.data(), v.size() * sizeof(T)); return v; }
void wr(const std::string & p, const void * d, size_t n) { std::ofstream f(p, std::ios::binary); f.write((const char *) d, n); }
int main(int c, char ** a) {
    std::string m = a[1], d = a[2];
    T2WConfig cfg = T2WConfig::deployment_defaults(T2WVersion::O5);
    cfg.preserve_o5_prompt = std::string(a[3]) == "deploy";
    Token2Mel t2m;
    if (!t2m.load_model(m + "/encoder.gguf", m + "/flow_matching.gguf", m + "/flow_extra.gguf", "cpu", 8, "", cfg) || !t2m.start_stream_with_prompt_cache_gguf(m + "/prompt_cache.gguf")) { printf("load\n"); return 1; }
    omni::vocoder::CausalHiFTModel hift;
    if (!hift.load(m + "/causal_hift.gguf", "cpu", 8)) { printf("hift\n"); return 1; }
    omni::vocoder::BoundedVocoderRunner voc(hift);
    voc.set_reference_noise(rd<float>(d + "/source.f32"));
    auto tok = rd<int32_t>(d + "/tokens.i32"); auto noise = rd<float>(d + "/noise.f32");
    std::vector<float> mels, pcms; std::vector<int32_t> counts;
    size_t at = 0, z = 0;
    for (int w = 0; at < tok.size(); w++) {
        int n = tok[at], fin = tok[at + 1]; at += 2;
        size_t t = size_t(fin ? n : n - 3) * 2;
        t2m.set_reference_noise(std::vector<float>(noise.begin() + z, noise.begin() + z + 80 * t)); z += 80 * t;
        std::vector<float> mel, pcm;
        if (!t2m.push_tokens(tok.data() + at, n, fin, mel)) { printf("window %d failed\n", w); return 1; }
        at += n;
        if (!voc.stream(mel, fin, pcm)) { printf("vocoder %d failed\n", w); return 1; }
        printf("window %d: %d tokens, %zu frames, %zu samples\n", w, n, mel.size() / 80, pcm.size());
        // the mel is channel by channel: keep it frame by frame
        size_t f = mel.size() / 80; size_t b = mels.size(); mels.resize(b + mel.size());
        for (size_t i = 0; i < f; i++) for (size_t k = 0; k < 80; k++) mels[b + i * 80 + k] = mel[k * f + i];
        pcms.insert(pcms.end(), pcm.begin(), pcm.end()); counts.push_back(int(f)); counts.push_back(int(pcm.size()));
        if (w < 2) { O5FlowSnapshot s; if (t2m.snapshot(s)) { std::string q = d + "/ref-snap-" + std::to_string(w); auto & h = s.cache;
            wr(q + "-confatt.f32", h.conformer_att_cache.data(), h.conformer_att_cache.size()); wr(q + "-confcnn.f32", h.conformer_cnn_cache.data(), h.conformer_cnn_cache.size());
            wr(q + "-estcnn.f32", h.estimator_cnn_cache.data(), h.estimator_cnn_cache.size()); } }
    }
    wr(d + "/ref-mel.f32", mels.data(), mels.size() * 4); wr(d + "/ref-pcm.f32", pcms.data(), pcms.size() * 4); wr(d + "/ref-counts.i32", counts.data(), counts.size() * 4);
}
