#include "arg.h"
#include "common.h"
#include "log.h"
#include "llama.h"

#include <algorithm>
#include <clocale>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <thread>
#include <vector>

namespace {

constexpr char SPEC_MAGIC[]     = "WLTAPSP2";
constexpr char RECORD_MAGIC[]   = "WLTAPRC1";
constexpr char GREEDY_MAGIC[]   = "WLTAPGR1";
constexpr char TOKENIZE_MAGIC[] = "WLTAPTK1";
constexpr char TOKENS_MAGIC[]   = "WLTAPTO1";

struct tap_args {
    std::string in;
    std::string out;
    std::string ref_in;
    uint64_t    ref_offset = 0;
    std::string ref_out;
    std::string tail_in;
    std::string tail_out;
    std::string greedy_out;
};

struct tap_seq {
    std::vector<llama_token> tokens;
    std::vector<std::pair<uint32_t, uint32_t>> ranges;
    bool greedy = false;
    bool ref    = false;

    bool scored(uint32_t p) const {
        for (const auto & r : ranges) {
            if (p >= r.first && p < r.second) {
                return true;
            }
        }
        return false;
    }
};

struct tap_spec {
    std::vector<llama_token> watch;
    uint32_t greedy_n = 0;
    std::vector<tap_seq> seqs;
};

#pragma pack(push, 1)
struct tap_record {
    uint32_t seq;
    uint32_t pos;
    int32_t  target;
    float    logp;
    int32_t  top1;
    float    logp_top1;
    int32_t  top2;
    float    logp_top2;
    float    entropy;
    float    kl_ref_new;
    float    kl_new_ref;
    float    logp_ref_target;
    int32_t  ref_top1;
};
#pragma pack(pop)

template <typename T>
bool read_pod(std::ifstream & in, T & v) {
    return bool(in.read(reinterpret_cast<char *>(&v), sizeof(v)));
}

template <typename T>
void write_pod(std::ofstream & out, const T & v) {
    out.write(reinterpret_cast<const char *>(&v), sizeof(v));
}

bool read_magic(std::ifstream & in, const char * magic) {
    char buf[8];
    return in.read(buf, 8) && std::memcmp(buf, magic, 8) == 0;
}

bool read_spec(const std::string & path, tap_spec & spec) {
    std::ifstream in(path, std::ios::binary);
    if (!in || !read_magic(in, SPEC_MAGIC)) {
        LOG_ERR("%s: %s is not a tap spec\n", __func__, path.c_str());
        return false;
    }
    uint32_t n_seq = 0;
    uint32_t n_watch = 0;
    if (!read_pod(in, n_seq) || !read_pod(in, n_watch)) {
        return false;
    }
    spec.watch.resize(n_watch);
    if (n_watch && !in.read(reinterpret_cast<char *>(spec.watch.data()), n_watch * sizeof(llama_token))) {
        return false;
    }
    if (!read_pod(in, spec.greedy_n)) {
        return false;
    }
    spec.seqs.resize(n_seq);
    for (auto & s : spec.seqs) {
        uint32_t n_tok = 0;
        uint32_t n_ranges = 0;
        uint32_t flags = 0;
        if (!read_pod(in, n_tok) || !read_pod(in, n_ranges) || !read_pod(in, flags) || n_tok == 0) {
            return false;
        }
        s.greedy = (flags & 1u) != 0;
        s.ref    = (flags & 2u) != 0;
        uint32_t prev_end = 0;
        for (uint32_t r = 0; r < n_ranges; ++r) {
            uint32_t b = 0;
            uint32_t e = 0;
            if (!read_pod(in, b) || !read_pod(in, e)) {
                return false;
            }
            if (b > e || e > n_tok - 1 || b < prev_end) {
                LOG_ERR("%s: bad score range [%u, %u) for %u tokens\n", __func__, b, e, n_tok);
                return false;
            }
            prev_end = e;
            s.ranges.emplace_back(b, e);
        }
        s.tokens.resize(n_tok);
        if (!in.read(reinterpret_cast<char *>(s.tokens.data()), n_tok * sizeof(llama_token))) {
            return false;
        }
    }
    return true;
}

bool parse_tap_args(int & argc, char ** argv, tap_args & args) {
    int w = 1;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto value = [&](std::string & dst) {
            if (i + 1 >= argc) {
                LOG_ERR("missing value for %s\n", a.c_str());
                return false;
            }
            dst = argv[++i];
            return true;
        };
        std::string offset;
        if (a == "--tap-in") {
            if (!value(args.in)) return false;
        } else if (a == "--tap-out") {
            if (!value(args.out)) return false;
        } else if (a == "--tap-ref-in") {
            if (!value(args.ref_in)) return false;
        } else if (a == "--tap-ref-offset") {
            if (!value(offset)) return false;
            args.ref_offset = std::stoull(offset);
        } else if (a == "--tap-ref-out") {
            if (!value(args.ref_out)) return false;
        } else if (a == "--tap-ref-tail-in") {
            if (!value(args.tail_in)) return false;
        } else if (a == "--tap-ref-tail-out") {
            if (!value(args.tail_out)) return false;
        } else if (a == "--tap-greedy-out") {
            if (!value(args.greedy_out)) return false;
        } else {
            argv[w++] = argv[i];
        }
    }
    argc = w;
    return true;
}

llama_model * load_model(common_params & params, bool vocab_only) {
    auto mparams = common_model_params_to_llama(params);
    mparams.vocab_only = vocab_only;
    std::vector<const char *> paths = { params.model.path.c_str() };
    for (const auto & s : params.model.shards) {
        paths.push_back(s.c_str());
    }
    if (paths.size() == 1) {
        return llama_model_load_from_file(paths[0], mparams);
    }
    return llama_model_load_from_splits(paths.data(), paths.size(), mparams);
}

int run_tokenize(common_params & params, const tap_args & args) {
    llama_model * model = load_model(params, true);
    if (!model) {
        LOG_ERR("unable to load vocab\n");
        return 1;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    std::ifstream in(args.in, std::ios::binary);
    if (!in || !read_magic(in, TOKENIZE_MAGIC)) {
        LOG_ERR("%s is not a tokenize request\n", args.in.c_str());
        return 1;
    }
    std::ofstream out(args.out, std::ios::binary);
    out.write(TOKENS_MAGIC, 8);
    uint32_t n_docs = 0;
    read_pod(in, n_docs);
    write_pod(out, n_docs);
    for (uint32_t d = 0; d < n_docs; ++d) {
        uint32_t n_pieces = 0;
        if (!read_pod(in, n_pieces)) {
            LOG_ERR("truncated tokenize request at doc %u\n", d);
            return 1;
        }
        std::vector<llama_token> doc;
        for (uint32_t p = 0; p < n_pieces; ++p) {
            uint8_t special = 0;
            uint32_t n_bytes = 0;
            if (!read_pod(in, special) || !read_pod(in, n_bytes)) {
                return 1;
            }
            std::string text(n_bytes, '\0');
            if (n_bytes && !in.read(text.data(), n_bytes)) {
                return 1;
            }
            const auto toks = common_tokenize(vocab, text, false, special != 0);
            doc.insert(doc.end(), toks.begin(), toks.end());
        }
        write_pod(out, uint32_t(doc.size()));
        out.write(reinterpret_cast<const char *>(doc.data()), doc.size() * sizeof(llama_token));
    }
    llama_model_free(model);
    return out ? 0 : 1;
}

int nearest_int(float fval) {
    float val = fval + 12582912.f;
    int i;
    std::memcpy(&i, &val, sizeof(int));
    return (i & 0x007fffff) - 0x00400000;
}

void score_position(int n_vocab, const float * logits, llama_token target, const std::vector<llama_token> & watch,
        const uint16_t * ref_in, const double * tail_in, uint16_t * ref_out, double * tail_out,
        tap_record & r, float * watch_out) {
    float max_logit = logits[0];
    float min_logit = logits[0];
    int top1 = 0;
    for (int i = 1; i < n_vocab; ++i) {
        if (logits[i] > max_logit) {
            max_logit = logits[i];
            top1 = i;
        }
        min_logit = std::min(min_logit, logits[i]);
    }
    int top2 = top1 == 0 ? 1 : 0;
    double sum_exp = 0.0;
    double sum_exp_logit = 0.0;
    for (int i = 0; i < n_vocab; ++i) {
        const float e = std::exp(logits[i] - max_logit);
        sum_exp += e;
        sum_exp_logit += e * (logits[i] - max_logit);
        if (i != top1 && logits[i] > logits[top2]) {
            top2 = i;
        }
    }
    const double lse = max_logit + std::log(sum_exp);
    r.target    = target;
    r.logp      = float(logits[target] - lse);
    r.top1      = top1;
    r.logp_top1 = float(max_logit - lse);
    r.top2      = top2;
    r.logp_top2 = float(logits[top2] - lse);
    r.entropy   = float(std::log(sum_exp) - sum_exp_logit / sum_exp);
    for (size_t w = 0; w < watch.size(); ++w) {
        watch_out[w] = float(logits[watch[w]] - lse);
    }

    if (ref_out) {
        min_logit = std::max(min_logit, max_logit - 16);
        const float scale = (max_logit - min_logit) / 65535.f;
        float * d = reinterpret_cast<float *>(ref_out);
        d[0] = scale;
        d[1] = float(min_logit - lse);
        uint16_t * q = ref_out + 4;
        if (scale) {
            const float inv_scale = 1 / scale;
            for (int i = 0; i < n_vocab; ++i) {
                q[i] = logits[i] > min_logit ? uint16_t(nearest_int(inv_scale * (logits[i] - min_logit))) : 0;
            }
        } else {
            std::memset(q, 0, n_vocab * sizeof(uint16_t));
        }
        if (tail_out) {
            double tail = 0.0;
            for (int i = 0; i < n_vocab; ++i) {
                if (q[i] == 0) {
                    tail += std::exp(double(logits[i]) - lse);
                }
            }
            *tail_out = tail;
        }
    }

    r.kl_ref_new = std::numeric_limits<float>::quiet_NaN();
    r.kl_new_ref = std::numeric_limits<float>::quiet_NaN();
    r.logp_ref_target = std::numeric_limits<float>::quiet_NaN();
    r.ref_top1 = -1;
    if (ref_in) {
        const float * d = reinterpret_cast<const float *>(ref_in);
        const float scale = d[0];
        const float min_log_prob = d[1];
        const uint16_t * q = ref_in + 4;
        double kl_ref_new = 0.0;
        double kl_new_ref = 0.0;
        double p_ref_kept = 0.0;
        double p_new_kept = 0.0;
        uint16_t q_max = 0;
        int ref_top1 = 0;
        for (int i = 0; i < n_vocab; ++i) {
            const float lp_ref = scale * q[i] + min_log_prob;
            const float lp_new = float(logits[i] - lse);
            if (lp_ref > -16.f) {
                kl_ref_new += std::exp(lp_ref) * (lp_ref - lp_new);
            }
            if (q[i] > 0) {
                const float p_new = std::exp(lp_new);
                kl_new_ref += p_new * (lp_new - lp_ref);
                p_new_kept += p_new;
                p_ref_kept += std::exp(lp_ref);
            }
            if (q[i] > q_max) {
                q_max = q[i];
                ref_top1 = i;
            }
        }
        const double p_new_tail = std::max(0.0, 1.0 - p_new_kept);
        double p_ref_tail = std::max(1e-12, 1.0 - p_ref_kept);
        if (p_ref_kept <= 0.0) {
            p_ref_tail = 1.0;
        } else if (tail_in) {
            // Rounding the kept log-probs can shift their sum by more than the
            // whole tail, so renormalize them against the stored exact tail.
            p_ref_tail = std::max(1e-30, *tail_in);
            kl_new_ref -= p_new_kept * std::log((1.0 - *tail_in) / p_ref_kept);
        }
        if (p_new_tail > 0.0) {
            kl_new_ref += p_new_tail * (std::log(p_new_tail) - std::log(p_ref_tail));
        }
        r.kl_ref_new = float(kl_ref_new);
        r.kl_new_ref = float(kl_new_ref);
        r.logp_ref_target = scale * q[target] + min_log_prob;
        r.ref_top1 = ref_top1;
    }
}

uint64_t ref_rows(const tap_spec & spec) {
    uint64_t rows = 0;
    for (const auto & s : spec.seqs) {
        if (s.ref) {
            for (const auto & r : s.ranges) {
                rows += r.second - r.first;
            }
        }
    }
    return rows;
}

double grouped_reverse_kl(const std::vector<float> & stock, const std::vector<float> & cand) {
    const int n = int(stock.size());
    const float max_s = *std::max_element(stock.begin(), stock.end());
    auto log_probs = [](const std::vector<float> & l) {
        double z = 0.0;
        const float m = *std::max_element(l.begin(), l.end());
        for (float x : l) {
            z += std::exp(double(x) - m);
        }
        std::vector<double> lp(l.size());
        for (size_t i = 0; i < l.size(); ++i) {
            lp[i] = double(l[i]) - m - std::log(z);
        }
        return lp;
    };
    const auto ls = log_probs(stock);
    const auto lc = log_probs(cand);
    double kl = 0.0;
    double tail_s = 0.0;
    double tail_c = 0.0;
    for (int i = 0; i < n; ++i) {
        if (stock[i] > max_s - 16) {
            kl += std::exp(lc[i]) * (lc[i] - ls[i]);
        } else {
            tail_s += std::exp(ls[i]);
            tail_c += std::exp(lc[i]);
        }
    }
    return kl + (tail_c > 0 ? tail_c * std::log(tail_c / tail_s) : 0.0);
}

double selftest_reverse_kl(const std::vector<float> & stock, const std::vector<float> & cand, bool with_tail) {
    const int n = int(stock.size());
    const size_t nv = 2 * ((size_t(n) + 1) / 2) + 4;
    std::vector<uint16_t> ref(nv);
    double tail = 0.0;
    tap_record r{};
    std::vector<float> watch;
    score_position(n, stock.data(), 0, {}, nullptr, nullptr, ref.data(), &tail, r, watch.data());
    score_position(n, cand.data(), 0, {}, ref.data(), with_tail ? &tail : nullptr, nullptr, nullptr, r, watch.data());
    return r.kl_new_ref;
}

int run_selftest() {
    const std::vector<float> flat(6, 1.5f);
    const double flat_kl = selftest_reverse_kl(flat, flat, true);
    printf("selftest: flat row KL(cand||stock) %.6e\n", flat_kl);
    if (!std::isfinite(flat_kl) || std::fabs(flat_kl) > 1e-6) {
        printf("SELFTEST_FAILED\n");
        return 1;
    }
    const std::vector<float> stock = {0.f, 6.f, -12.f, -13.f, -14.f, -30.f};
    const std::vector<float> cand  = {0.f, 6.f, -12.f, -13.f, 1.f, -30.f};
    const double unpinned = selftest_reverse_kl(stock, cand, false);
    const double got = selftest_reverse_kl(stock, cand, true);
    const double want = grouped_reverse_kl(stock, cand);
    printf("selftest: promoted tail token KL(cand||stock) %.6e, exact grouped %.6e, without the stored tail %.6e\n",
           got, want, unpinned);
    if (!std::isfinite(got) || std::fabs(got - want) > 1e-4 * want + 1e-9) {
        printf("SELFTEST_FAILED\n");
        return 1;
    }
    printf("SELFTEST_OK\n");
    return 0;
}

int argmax(const float * logits, int n_vocab) {
    return int(std::max_element(logits, logits + n_vocab) - logits);
}

int run_score(common_params & params, const tap_args & args) {
    tap_spec spec;
    if (!read_spec(args.in, spec)) {
        return 1;
    }
    size_t need_ctx = 0;
    for (const auto & s : spec.seqs) {
        need_ctx = std::max(need_ctx, s.tokens.size() + (s.greedy ? spec.greedy_n : 0));
    }
    if (size_t(params.n_ctx) < need_ctx) {
        LOG_ERR("context %d is shorter than the longest sequence, %zu tokens\n", params.n_ctx, need_ctx);
        return 1;
    }
    params.n_parallel = 1;

    llama_backend_init();
    llama_numa_init(params.numa);
    auto init = common_init_from_params(params);
    llama_model * model = init->model();
    llama_context * ctx = init->context();
    if (!model || !ctx) {
        LOG_ERR("unable to load model or create context\n");
        return 1;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);
    const size_t nv = 2 * ((size_t(n_vocab) + 1) / 2) + 4;
    for (llama_token w : spec.watch) {
        if (w < 0 || w >= n_vocab) {
            LOG_ERR("watch token %d is outside the vocabulary\n", w);
            return 1;
        }
    }

    std::ifstream ref_in;
    if (!args.ref_in.empty()) {
        ref_in.open(args.ref_in, std::ios::binary);
        if (!ref_in || !ref_in.seekg(std::streamoff(args.ref_offset))) {
            LOG_ERR("cannot open reference %s at %llu\n", args.ref_in.c_str(), (unsigned long long) args.ref_offset);
            return 1;
        }
        const uint64_t rows = ref_rows(spec);
        ref_in.seekg(0, std::ios::end);
        const uint64_t have = uint64_t(ref_in.tellg()) - args.ref_offset;
        const uint64_t want = rows * nv * sizeof(uint16_t);
        if (have != want) {
            LOG_ERR("reference holds %llu bytes after the offset, but %llu rows of %zu values for this vocabulary need %llu\n",
                    (unsigned long long) have, (unsigned long long) rows, nv, (unsigned long long) want);
            return 1;
        }
        ref_in.seekg(std::streamoff(args.ref_offset));
    }
    std::ifstream tail_in;
    if (!args.tail_in.empty()) {
        if (!ref_in.is_open()) {
            LOG_ERR("--tap-ref-tail-in needs --tap-ref-in\n");
            return 1;
        }
        tail_in.open(args.tail_in, std::ios::binary | std::ios::ate);
        const uint64_t want = ref_rows(spec) * sizeof(double);
        if (!tail_in || uint64_t(tail_in.tellg()) != want) {
            LOG_ERR("cannot read %llu bytes of tail mass from %s\n", (unsigned long long) want, args.tail_in.c_str());
            return 1;
        }
        tail_in.seekg(0);
    }
    std::ofstream ref_out;
    if (!args.ref_out.empty()) {
        ref_out.open(args.ref_out, std::ios::binary);
        if (!ref_out) {
            LOG_ERR("cannot open %s\n", args.ref_out.c_str());
            return 1;
        }
    }
    std::ofstream tail_out;
    if (!args.tail_out.empty()) {
        if (!ref_out.is_open()) {
            LOG_ERR("--tap-ref-tail-out needs --tap-ref-out\n");
            return 1;
        }
        tail_out.open(args.tail_out, std::ios::binary);
        if (!tail_out) {
            LOG_ERR("cannot open %s\n", args.tail_out.c_str());
            return 1;
        }
    }
    std::ofstream out(args.out, std::ios::binary);
    if (!out) {
        LOG_ERR("cannot open %s\n", args.out.c_str());
        return 1;
    }
    out.write(RECORD_MAGIC, 8);
    write_pod(out, uint32_t(spec.watch.size()));
    write_pod(out, uint32_t(sizeof(tap_record) + spec.watch.size() * sizeof(float)));
    out.write(reinterpret_cast<const char *>(spec.watch.data()), spec.watch.size() * sizeof(llama_token));

    std::ofstream greedy_out;
    if (!args.greedy_out.empty()) {
        greedy_out.open(args.greedy_out, std::ios::binary);
        if (!greedy_out) {
            LOG_ERR("cannot open %s\n", args.greedy_out.c_str());
            return 1;
        }
        greedy_out.write(GREEDY_MAGIC, 8);
        write_pod(greedy_out, spec.greedy_n);
    }

    const int n_batch = std::max(1, std::min(params.n_batch, params.n_ctx));
    const int n_threads = std::max(1, int(params.cpuparams_batch.n_threads));
    common_batch batch(ctx);

    std::vector<uint16_t> ref_in_buf;
    std::vector<uint16_t> ref_out_buf;
    std::vector<double> tail_in_buf;
    std::vector<double> tail_out_buf;
    std::vector<tap_record> recs;
    std::vector<float> watch_vals;
    std::vector<float> last_logits(n_vocab);
    const size_t nw = spec.watch.size();
    size_t n_scored = 0;

    for (uint32_t si = 0; si < spec.seqs.size(); ++si) {
        const tap_seq & s = spec.seqs[si];
        const int n_tok = int(s.tokens.size());
        llama_memory_clear(llama_get_memory(ctx), true);
        for (int start = 0; start < n_tok; start += n_batch) {
            const int end = std::min(n_tok, start + n_batch);
            batch.clear();
            std::vector<int> out_pos;
            std::vector<int32_t> out_idx;
            for (int p = start; p < end; ++p) {
                const bool scored = s.scored(uint32_t(p));
                const bool last = s.greedy && p == n_tok - 1;
                const int32_t bi = batch.add(s.tokens[p], p, 0, scored || last);
                if (scored || last) {
                    out_pos.push_back(p);
                    out_idx.push_back(bi);
                }
            }
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
                LOG_ERR("decode failed at seq %u pos %d\n", si, start);
                return 1;
            }
            if (out_pos.empty()) {
                continue;
            }
            std::vector<int> idx;
            std::vector<const float *> rows;
            for (size_t k = 0; k < out_pos.size(); ++k) {
                if (s.scored(uint32_t(out_pos[k]))) {
                    idx.push_back(int(k));
                    rows.push_back(llama_get_logits_ith(ctx, out_idx[k]));
                } else {
                    std::memcpy(last_logits.data(), llama_get_logits_ith(ctx, out_idx[k]), n_vocab * sizeof(float));
                }
            }
            const size_t n = idx.size();
            if (n == 0) {
                continue;
            }
            recs.assign(n, tap_record{});
            watch_vals.assign(n * nw, 0.f);
            const bool use_ref_in  = ref_in.is_open() && s.ref;
            const bool use_ref_out = ref_out.is_open() && s.ref;
            if (use_ref_in) {
                ref_in_buf.resize(n * nv);
                if (!ref_in.read(reinterpret_cast<char *>(ref_in_buf.data()), ref_in_buf.size() * sizeof(uint16_t))) {
                    LOG_ERR("reference ran out at seq %u\n", si);
                    return 1;
                }
            }
            if (use_ref_out) {
                ref_out_buf.resize(n * nv);
                tail_out_buf.resize(n);
            }
            const bool use_tail_in = use_ref_in && tail_in.is_open();
            if (use_tail_in) {
                tail_in_buf.resize(n);
                if (!tail_in.read(reinterpret_cast<char *>(tail_in_buf.data()), n * sizeof(double))) {
                    LOG_ERR("tail mass ran out at seq %u\n", si);
                    return 1;
                }
            }
            auto work = [&](int t) {
                for (size_t j = size_t(t); j < n; j += size_t(n_threads)) {
                    const int k = idx[j];
                    const int p = out_pos[k];
                    tap_record & r = recs[j];
                    r.seq = si;
                    r.pos = uint32_t(p);
                    score_position(n_vocab, rows[j], s.tokens[p + 1], spec.watch,
                        use_ref_in ? ref_in_buf.data() + j * nv : nullptr,
                        use_tail_in ? tail_in_buf.data() + j : nullptr,
                        use_ref_out ? ref_out_buf.data() + j * nv : nullptr,
                        use_ref_out && tail_out.is_open() ? tail_out_buf.data() + j : nullptr,
                        r, watch_vals.data() + j * nw);
                }
            };
            std::vector<std::thread> workers;
            for (int t = 1; t < n_threads; ++t) {
                workers.emplace_back(work, t);
            }
            work(0);
            for (auto & th : workers) {
                th.join();
            }
            for (size_t j = 0; j < n; ++j) {
                out.write(reinterpret_cast<const char *>(&recs[j]), sizeof(tap_record));
                out.write(reinterpret_cast<const char *>(watch_vals.data() + j * nw), nw * sizeof(float));
            }
            if (use_ref_out) {
                ref_out.write(reinterpret_cast<const char *>(ref_out_buf.data()), ref_out_buf.size() * sizeof(uint16_t));
                if (tail_out.is_open()) {
                    tail_out.write(reinterpret_cast<const char *>(tail_out_buf.data()), n * sizeof(double));
                }
            }
            n_scored += n;
        }
        if (s.greedy && greedy_out.is_open()) {
            std::vector<llama_token> gen;
            llama_token tok = argmax(last_logits.data(), n_vocab);
            for (uint32_t g = 0; g < spec.greedy_n; ++g) {
                gen.push_back(tok);
                if (g + 1 == spec.greedy_n) {
                    break;
                }
                batch.clear();
                batch.add(tok, n_tok + int(g), 0, true);
                if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
                    LOG_ERR("greedy decode failed at seq %u step %u\n", si, g);
                    return 1;
                }
                tok = argmax(llama_get_logits_ith(ctx, 0), n_vocab);
            }
            write_pod(greedy_out, si);
            greedy_out.write(reinterpret_cast<const char *>(gen.data()), gen.size() * sizeof(llama_token));
        }
        LOG_INF("seq %u/%zu: %d tokens, %zu scored so far\n", si + 1, spec.seqs.size(), n_tok, n_scored);
    }
    llama_perf_context_print(ctx);
    out.flush();
    const bool ok = out.good() && (!ref_out.is_open() || ref_out.flush().good()) &&
                    (!tail_out.is_open() || tail_out.flush().good()) &&
                    (!greedy_out.is_open() || greedy_out.flush().good());
    if (ok) {
        LOG("TAP_DONE scored=%zu\n", n_scored);
    }
    llama_backend_free();
    return ok ? 0 : 1;
}

}

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");
    if (argc < 2) {
        fprintf(stderr, "usage: %s tokenize|score --tap-in FILE --tap-out FILE [--tap-ref-in FILE [--tap-ref-offset N]] "
                        "[--tap-ref-tail-in FILE] [--tap-ref-out FILE [--tap-ref-tail-out FILE]] [--tap-greedy-out FILE] <llama args>\n", argv[0]);
        return 1;
    }
    const std::string mode = argv[1];
    if (mode == "selftest") {
        return run_selftest();
    }
    argv[1] = argv[0];
    ++argv;
    --argc;

    tap_args args;
    if (!parse_tap_args(argc, argv, args) || args.in.empty() || args.out.empty()) {
        fprintf(stderr, "--tap-in and --tap-out are required\n");
        return 1;
    }
    common_params params;
    params.escape = false;
    common_init();
    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_PERPLEXITY)) {
        return 1;
    }
    if (mode == "tokenize") {
        return run_tokenize(params, args);
    }
    if (mode == "score") {
        return run_score(params, args);
    }
    fprintf(stderr, "unknown mode %s\n", mode.c_str());
    return 1;
}
