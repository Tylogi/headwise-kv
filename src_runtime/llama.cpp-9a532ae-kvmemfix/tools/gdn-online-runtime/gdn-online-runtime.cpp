#include "arg.h"
#include "common.h"
#include "log.h"
#include "llama-cpp.h"
#include "llama.h"

#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <clocale>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

extern "C" {
GGML_BACKEND_API bool qwen35_gdn_cuda_is_device_ptr(const void * ptr);
GGML_BACKEND_API int  qwen35_gdn_cuda_alloc_float(float ** ptr, size_t n);
GGML_BACKEND_API int  qwen35_gdn_cuda_alloc_double(double ** ptr, size_t n);
GGML_BACKEND_API void qwen35_gdn_cuda_free(void * ptr);
GGML_BACKEND_API int  qwen35_gdn_cuda_patch_metric_adam(
        ggml_backend_t backend,
        float * y, const float * target, const float * h,
        float * w, float * m, float * v, double * metric_sums,
        int in_dim, int out_dim, int step, float lr, float grad_clip,
        int compute_metric, double * cos_out, double * rel_mse_out);
GGML_BACKEND_API int  qwen35_gdn_cuda_event_record(ggml_backend_t backend, void ** event_ptr);
GGML_BACKEND_API int  qwen35_gdn_cuda_event_wait(ggml_backend_t backend, void * event_ptr);
GGML_BACKEND_API void qwen35_gdn_cuda_event_free(void * event_ptr);
}

static int env_i(const char * name, int def) {
    const char * v = std::getenv(name);
    if (!v || !v[0]) {
        return def;
    }
    char * end = nullptr;
    long x = std::strtol(v, &end, 10);
    return end && *end == '\0' ? (int) x : def;
}

static double env_f(const char * name, double def) {
    const char * v = std::getenv(name);
    if (!v || !v[0]) {
        return def;
    }
    char * end = nullptr;
    double x = std::strtod(v, &end);
    return end && *end == '\0' ? x : def;
}

static std::string env_s(const char * name, const char * def) {
    const char * v = std::getenv(name);
    return v && v[0] ? std::string(v) : std::string(def);
}

static void set_env_swa_window(int v) {
#if defined(_WIN32)
    _putenv_s("QWEN35_EFFECTIVE_SWA_WINDOW", std::to_string(v).c_str());
#else
    setenv("QWEN35_EFFECTIVE_SWA_WINDOW", std::to_string(v).c_str(), 1);
#endif
}

static void set_env_force_swa(int v) {
#if defined(_WIN32)
    _putenv_s("QWEN35_FORCE_FULL_ATTN_SWA", std::to_string(v).c_str());
#else
    setenv("QWEN35_FORCE_FULL_ATTN_SWA", std::to_string(v).c_str(), 1);
#endif
}

static void set_env_async_callback(void) {
#if defined(_WIN32)
    _putenv_s("GGML_SCHED_CALLBACK_NO_SYNC", "1");
#else
    setenv("GGML_SCHED_CALLBACK_NO_SYNC", "1", 1);
#endif
}

static std::set<std::string> parse_components(const std::string & s) {
    std::set<std::string> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) {
            out.insert(item);
        }
    }
    return out;
}

static bool parse_layer_name(const char * name, std::string & base, int & layer) {
    const std::string s(name ? name : "");
    const size_t p = s.rfind('-');
    if (p == std::string::npos || p + 1 >= s.size()) {
        return false;
    }
    base = s.substr(0, p);
    char * end = nullptr;
    long v = std::strtol(s.c_str() + p + 1, &end, 10);
    if (!end || *end != '\0' || v < 0 || v > 100000) {
        return false;
    }
    layer = (int) v;
    return true;
}

struct metrics_accum {
    double nll = 0.0;
    double nll2 = 0.0;
    int64_t count = 0;
};

struct recon_accum {
    double cos = 0.0;
    double rel_mse = 0.0;
    int64_t count = 0;
};

static double token_nll(int n_vocab, const float * logits, int token) {
    float max_logit = -std::numeric_limits<float>::infinity();
    for (int i = 0; i < n_vocab; ++i) {
        max_logit = std::max(max_logit, logits[i]);
    }
    double sum = 0.0;
    for (int i = 0; i < n_vocab; ++i) {
        sum += std::exp((double) logits[i] - max_logit);
    }
    return (double) max_logit + std::log(sum) - logits[token];
}

struct gpu_matrix {
    int in = 0;
    int out = 0;
    double lr = 1e-6;
    double grad_clip = 1.0;
    int step = 0;
    float * w = nullptr;
    float * m = nullptr;
    float * v = nullptr;
    double * metric_sums = nullptr;

    ~gpu_matrix() {
        qwen35_gdn_cuda_free(w);
        qwen35_gdn_cuda_free(m);
        qwen35_gdn_cuda_free(v);
        qwen35_gdn_cuda_free(metric_sums);
    }

    bool init(int in_dim, int out_dim, double lr_in, double clip_in) {
        if (in == in_dim && out == out_dim) {
            return true;
        }
        qwen35_gdn_cuda_free(w);
        qwen35_gdn_cuda_free(m);
        qwen35_gdn_cuda_free(v);
        qwen35_gdn_cuda_free(metric_sums);
        w = nullptr;
        m = nullptr;
        v = nullptr;
        metric_sums = nullptr;
        in = in_dim;
        out = out_dim;
        lr = lr_in;
        grad_clip = clip_in;
        const size_t n = (size_t) in * (size_t) out;
        step = 0;
        return qwen35_gdn_cuda_alloc_float(&w, n) == 0 &&
               qwen35_gdn_cuda_alloc_float(&m, n) == 0 &&
               qwen35_gdn_cuda_alloc_float(&v, n) == 0 &&
               qwen35_gdn_cuda_alloc_double(&metric_sums, 256 * 4) == 0;
    }
};

struct component_data {
    float * pred = nullptr;
    const float * target = nullptr;
    bool seen_target = false;
    bool seen_pred = false;
    int dim = 0;
    double last_cos = 0.0;
    double last_rel_mse = 0.0;
};

struct online_state {
    int layer = 16;
    int teacher_swa = 8192;
    int student_swa = 4096;
    int max_tokens = 8192;
    int freeze_tokens = 4096;
    int log_every = 128;
    int prefix_batch = 512;
    double lr = 1e-6;
    double grad_clip = 1.0;
    fs::path out_json;
    std::set<std::string> components;

    int token_index = 0;
    bool prefill_mode = false;
    int scored = 0;
    double prefix_sec = 0.0;
    double teacher_sec = 0.0;
    double student_sec = 0.0;
    double update_sec = 0.0;
    std::vector<uint8_t> bytes;
    std::vector<float> scratch;
    const float * h_teacher = nullptr;
    const float * h_student = nullptr;
    int h_dim = 0;
    std::vector<std::string> component_order = {"qkv", "z", "beta", "alpha"};
    std::map<std::string, component_data> comp;
    std::map<std::string, gpu_matrix> mats;
    std::map<std::string, recon_accum> recon;
    metrics_accum nll;
    std::ofstream jsonl;
    std::chrono::high_resolution_clock::time_point t0;
    ggml_backend_t teacher_backend = nullptr;
    void * teacher_done_event = nullptr;
    bool failed = false;
    std::string fail_reason;
};

struct cb_role {
    online_state * st = nullptr;
    bool teacher = false;
};

static std::string normalize_component_name(const std::string & base) {
    if (base == "linear_attn_qkv_mixed") {
        return "qkv";
    }
    return base;
}

static bool online_cb_eval(ggml_tensor * t, bool ask, void * user_data) {
    auto * role = (cb_role *) user_data;
    online_state & st = *role->st;
    std::string base;
    int layer = -1;
    if (!parse_layer_name(t->name, base, layer) || layer != st.layer) {
        return true;
    }
    const std::string cname = normalize_component_name(base);
    const bool is_h = base == "attn_norm";
    const bool is_comp = st.components.find(cname) != st.components.end();
    const bool want = is_h || is_comp;
    if (ask) {
        return !st.prefill_mode && want;
    }
    if (st.prefill_mode) {
        return true;
    }
    if (!want) {
        return true;
    }
    ggml_backend_t backend = ggml_backend_sched_current_eval_backend();
    if (role->teacher) {
        st.teacher_backend = backend;
    }
    if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t) || !qwen35_gdn_cuda_is_device_ptr(t->data)) {
        st.failed = true;
        st.fail_reason = std::string("expected contiguous CUDA F32 tensor at ") + t->name;
        return false;
    }

    if (is_h) {
        if (role->teacher) {
            st.h_teacher = (const float *) t->data;
        } else {
            st.h_student = (const float *) t->data;
            st.h_dim = (int) ggml_nelements(t);
        }
        return true;
    }

    auto & cd = st.comp[cname];
    cd.dim = (int) ggml_nelements(t);
    if (role->teacher) {
        cd.target = (const float *) t->data;
        cd.seen_target = true;
        return true;
    }

    cd.pred = (float *) t->data;
    if (st.h_student != nullptr && cd.target != nullptr) {
        auto & mat = st.mats[cname];
        if (!mat.init(st.h_dim, cd.dim, st.lr, st.grad_clip)) {
            st.failed = true;
            st.fail_reason = std::string("CUDA allocation failed for ") + cname;
            return false;
        }
        mat.step += 1;
        const bool metric_now =
            ((st.token_index + 1 - st.freeze_tokens) % st.log_every == 0) ||
            (st.token_index + 1 >= st.max_tokens);
        if (st.teacher_done_event != nullptr) {
            const int ev_rc = qwen35_gdn_cuda_event_wait(backend, st.teacher_done_event);
            if (ev_rc != 0) {
                st.failed = true;
                st.fail_reason = std::string("CUDA event wait failed for ") + cname + " rc=" + std::to_string(ev_rc);
                return false;
            }
        }
        const auto tc0 = std::chrono::high_resolution_clock::now();
        const int rc = qwen35_gdn_cuda_patch_metric_adam(
            backend, cd.pred, cd.target, st.h_student,
            mat.w, mat.m, mat.v, mat.metric_sums,
            mat.in, mat.out, mat.step, (float) mat.lr, (float) mat.grad_clip,
            metric_now ? 1 : 0, &cd.last_cos, &cd.last_rel_mse);
        const auto tc1 = std::chrono::high_resolution_clock::now();
        st.update_sec += std::chrono::duration<double>(tc1 - tc0).count();
        if (rc != 0) {
            st.failed = true;
            st.fail_reason = std::string("CUDA patch/update failed for ") + cname + " rc=" + std::to_string(rc);
            return false;
        }

        if (metric_now) {
            auto & r = st.recon[cname];
            r.cos += cd.last_cos;
            r.rel_mse += cd.last_rel_mse;
            r.count += 1;
        }
    }
    cd.seen_pred = true;
    return true;
}

static void update_online(online_state & st) {
    (void) st;
}

static void accumulate_recon(online_state & st) {
    (void) st;
}

static void clear_seen(online_state & st) {
    st.h_teacher = nullptr;
    st.h_student = nullptr;
    st.h_dim = 0;
    for (auto & kv : st.comp) {
        kv.second.seen_pred = false;
        kv.second.seen_target = false;
        kv.second.pred = nullptr;
        kv.second.target = nullptr;
    }
}

static void log_progress(online_state & st, int token_pos) {
    const auto now = std::chrono::high_resolution_clock::now();
    const double sec = std::chrono::duration<double>(now - st.t0).count();
    const double ppl = st.nll.count > 0 ? std::exp(st.nll.nll / st.nll.count) : 0.0;

    std::ostringstream oss;
    oss << "{\"token\":" << token_pos
        << ",\"scored\":" << st.nll.count
        << ",\"elapsed_sec\":" << sec
        << ",\"decode_tok_per_s\":" << (st.nll.count > 0 ? st.nll.count / sec : 0.0)
        << ",\"prefix_sec\":" << st.prefix_sec
        << ",\"teacher_sec\":" << st.teacher_sec
        << ",\"student_sec\":" << st.student_sec
        << ",\"update_sec\":" << st.update_sec
        << ",\"ppl\":" << ppl;
    for (const auto & cname : st.component_order) {
        const auto it = st.comp.find(cname);
        if (it == st.comp.end() || !it->second.seen_pred || !it->second.seen_target) {
            continue;
        }
        oss << ",\"" << cname << "_cos\":" << it->second.last_cos
            << ",\"" << cname << "_rel_mse\":" << it->second.last_rel_mse;
        const auto rit = st.recon.find(cname);
        if (rit != st.recon.end() && rit->second.count > 0) {
            oss << ",\"" << cname << "_mean_cos\":" << (rit->second.cos / rit->second.count)
                << ",\"" << cname << "_mean_rel_mse\":" << (rit->second.rel_mse / rit->second.count);
        }
    }
    oss << "}\n";
    const std::string line = oss.str();
    st.jsonl << line;
    st.jsonl.flush();
    LOG_INF("%s", line.c_str());
}

static bool run_online(llama_model * model, llama_context * ctx_student, llama_context * ctx_teacher, common_params & params, online_state & st) {
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);
    std::vector<llama_token> tokens = common_tokenize(ctx_student, params.prompt, true);

    if ((int) tokens.size() < 2) {
        LOG_ERR("%s: not enough tokens\n", __func__);
        return false;
    }
    const int n = std::min<int>(st.max_tokens, (int) tokens.size() - 1);
    const int start_serial = std::min(std::max(st.freeze_tokens, 0), n);
    LOG_INF("%s: tokens=%d serial_start=%d scored_tail=%d layer=%d teacher_swa=%d student_swa=%d freeze=%d prefix_batch=%d components=%s\n",
            __func__, n, start_serial, std::max(0, n - start_serial - 1), st.layer, st.teacher_swa, st.student_swa, st.freeze_tokens, st.prefix_batch, env_s("QWEN35_GDN_ONLINE_COMPONENTS", "qkv,z,beta,alpha").c_str());

    llama_memory_clear(llama_get_memory(ctx_student), true);
    llama_memory_clear(llama_get_memory(ctx_teacher), true);

    llama_batch batch_student = llama_batch_init(std::max(st.prefix_batch, 1), 0, 1);
    llama_batch batch_teacher = llama_batch_init(std::max(st.prefix_batch, 1), 0, 1);
    st.t0 = std::chrono::high_resolution_clock::now();

    st.prefill_mode = true;
    for (int p = 0; p < start_serial; p += st.prefix_batch) {
        const int bs = std::min(st.prefix_batch, start_serial - p);
        common_batch_clear(batch_teacher);
        for (int k = 0; k < bs; ++k) {
            common_batch_add(batch_teacher, tokens[p + k], p + k, {0}, false);
        }
        set_env_swa_window(st.teacher_swa);
        auto tp0 = std::chrono::high_resolution_clock::now();
        if (llama_decode(ctx_teacher, batch_teacher)) {
            LOG_ERR("%s: teacher prefix decode failed at pos=%d\n", __func__, p);
            llama_batch_free(batch_student);
            llama_batch_free(batch_teacher);
            return false;
        }
        if (st.failed) {
            LOG_ERR("%s: callback failed during teacher prefix at pos=%d: %s\n", __func__, p, st.fail_reason.c_str());
            llama_batch_free(batch_student);
            llama_batch_free(batch_teacher);
            return false;
        }
        auto tp1 = std::chrono::high_resolution_clock::now();

        common_batch_clear(batch_student);
        for (int k = 0; k < bs; ++k) {
            common_batch_add(batch_student, tokens[p + k], p + k, {0}, false);
        }
        set_env_swa_window(st.student_swa);
        if (llama_decode(ctx_student, batch_student)) {
            LOG_ERR("%s: student prefix decode failed at pos=%d\n", __func__, p);
            llama_batch_free(batch_student);
            llama_batch_free(batch_teacher);
            return false;
        }
        if (st.failed) {
            LOG_ERR("%s: callback failed during student prefix at pos=%d: %s\n", __func__, p, st.fail_reason.c_str());
            llama_batch_free(batch_student);
            llama_batch_free(batch_teacher);
            return false;
        }
        auto tp2 = std::chrono::high_resolution_clock::now();
        st.prefix_sec += std::chrono::duration<double>(tp2 - tp0).count();
        LOG_INF("%s: prefix %d/%d done\n", __func__, p + bs, start_serial);
    }
    st.prefill_mode = false;

    for (int i = start_serial; i < n; ++i) {
        st.token_index = i;
        clear_seen(st);

        common_batch_clear(batch_teacher);
        common_batch_add(batch_teacher, tokens[i], i, {0}, false);
        set_env_swa_window(st.teacher_swa);
        const auto tt0 = std::chrono::high_resolution_clock::now();
        if (llama_decode(ctx_teacher, batch_teacher)) {
            LOG_ERR("%s: teacher decode failed at token=%d\n", __func__, i);
            llama_batch_free(batch_student);
            llama_batch_free(batch_teacher);
            return false;
        }
        if (st.failed) {
            LOG_ERR("%s: callback failed during teacher decode at token=%d: %s\n", __func__, i, st.fail_reason.c_str());
            llama_batch_free(batch_student);
            llama_batch_free(batch_teacher);
            return false;
        }
        if (st.teacher_backend == nullptr) {
            LOG_ERR("%s: teacher backend was not captured at token=%d\n", __func__, i);
            llama_batch_free(batch_student);
            llama_batch_free(batch_teacher);
            return false;
        }
        const int ev_rc = qwen35_gdn_cuda_event_record(st.teacher_backend, &st.teacher_done_event);
        if (ev_rc != 0) {
            LOG_ERR("%s: teacher event record failed at token=%d rc=%d\n", __func__, i, ev_rc);
            llama_batch_free(batch_student);
            llama_batch_free(batch_teacher);
            return false;
        }
        const auto tt1 = std::chrono::high_resolution_clock::now();
        st.teacher_sec += std::chrono::duration<double>(tt1 - tt0).count();

        common_batch_clear(batch_student);
        common_batch_add(batch_student, tokens[i], i, {0}, true);
        set_env_swa_window(st.student_swa);
        const auto ts0 = std::chrono::high_resolution_clock::now();
        if (llama_decode(ctx_student, batch_student)) {
            LOG_ERR("%s: student decode failed at token=%d\n", __func__, i);
            llama_batch_free(batch_student);
            llama_batch_free(batch_teacher);
            return false;
        }
        if (st.failed) {
            LOG_ERR("%s: callback failed during student decode at token=%d: %s\n", __func__, i, st.fail_reason.c_str());
            llama_batch_free(batch_student);
            llama_batch_free(batch_teacher);
            return false;
        }
        const auto ts1 = std::chrono::high_resolution_clock::now();
        st.student_sec += std::chrono::duration<double>(ts1 - ts0).count();

        if (i + 1 < n) {
            const float * logits = llama_get_logits(ctx_student);
            const double v = token_nll(n_vocab, logits, tokens[i + 1]);
            st.nll.nll += v;
            st.nll.nll2 += v * v;
            st.nll.count += 1;
        }

        accumulate_recon(st);
        update_online(st);
        if ((i + 1 - start_serial) % st.log_every == 0 || i + 1 == n) {
            log_progress(st, i + 1);
        }
    }

    llama_synchronize(ctx_student);
    llama_synchronize(ctx_teacher);
    llama_batch_free(batch_student);
    llama_batch_free(batch_teacher);
    return true;
}

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");
    common_init();

    online_state st;
    st.layer = env_i("QWEN35_GDN_ONLINE_LAYER", 16);
    st.teacher_swa = env_i("QWEN35_GDN_ONLINE_TEACHER_SWA", 8192);
    st.student_swa = env_i("QWEN35_GDN_ONLINE_STUDENT_SWA", 4096);
    st.max_tokens = env_i("QWEN35_GDN_ONLINE_TOKENS", 8192);
    st.freeze_tokens = env_i("QWEN35_GDN_ONLINE_FREEZE_TOKENS", 4096);
    st.log_every = env_i("QWEN35_GDN_ONLINE_LOG_EVERY", 128);
    st.prefix_batch = env_i("QWEN35_GDN_ONLINE_PREFIX_BATCH", 512);
    st.lr = env_f("QWEN35_GDN_ONLINE_LR", 1e-6);
    st.grad_clip = env_f("QWEN35_GDN_ONLINE_GRAD_CLIP", 1.0);
    st.out_json = fs::path(env_s("QWEN35_GDN_ONLINE_OUT", "outputs/gdn_ppl/qwen35_gdn_online_runtime.jsonl"));
    st.components = parse_components(env_s("QWEN35_GDN_ONLINE_COMPONENTS", "qkv,z,beta,alpha"));

    common_params params;
    params.escape = false;
    params.warmup = false;
    params.n_batch = std::max(st.prefix_batch, 1);
    params.n_ubatch = std::max(st.prefix_batch, 1);

    cb_role student_role{&st, false};
    cb_role teacher_role{&st, true};

    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_PERPLEXITY)) {
        return 1;
    }

    params.cb_eval = online_cb_eval;
    params.cb_eval_user_data = &student_role;
    params.n_batch = std::max(st.prefix_batch, 1);
    params.n_ubatch = std::max(st.prefix_batch, 1);

    set_env_force_swa(st.teacher_swa);
    set_env_async_callback();
    llama_backend_init();
    llama_numa_init(params.numa);

    auto mparams = common_model_params_to_llama(params);
    auto cparams_student = common_context_params_to_llama(params);
    auto cparams_teacher = cparams_student;
    cparams_student.cb_eval = online_cb_eval;
    cparams_student.cb_eval_user_data = &student_role;
    cparams_teacher.cb_eval = online_cb_eval;
    cparams_teacher.cb_eval_user_data = &teacher_role;

    llama_model_ptr model;
    model.reset(llama_model_load_from_file(params.model.path.c_str(), mparams));
    if (!model) {
        LOG_ERR("%s: failed to load model '%s'\n", __func__, params.model.path.c_str());
        llama_backend_free();
        return 1;
    }

    llama_context_ptr ctx_student;
    llama_context_ptr ctx_teacher;
    set_env_swa_window(st.student_swa);
    ctx_student.reset(llama_init_from_model(model.get(), cparams_student));
    set_env_swa_window(st.teacher_swa);
    ctx_teacher.reset(llama_init_from_model(model.get(), cparams_teacher));
    if (!ctx_student || !ctx_teacher) {
        LOG_ERR("%s: failed to create contexts\n", __func__);
        llama_backend_free();
        return 1;
    }

    fs::create_directories(st.out_json.parent_path());
    st.jsonl.open(st.out_json, std::ios::out | std::ios::trunc);
    st.jsonl
        << "{\"event\":\"config\""
        << ",\"layer\":" << st.layer
        << ",\"teacher_swa\":" << st.teacher_swa
        << ",\"student_swa\":" << st.student_swa
        << ",\"max_tokens\":" << st.max_tokens
        << ",\"freeze_tokens\":" << st.freeze_tokens
        << ",\"prefix_batch\":" << st.prefix_batch
        << ",\"lr\":" << st.lr
        << ",\"components\":\"" << env_s("QWEN35_GDN_ONLINE_COMPONENTS", "qkv,z,beta,alpha") << "\""
        << ",\"graph\":\"teacher=SWA8k, student=SWA4k, additive hW patches at qkv/z/beta/alpha before downstream GDN\""
        << "}\n";
    st.jsonl.flush();

    LOG_INF("%s\n", common_params_get_system_info(params).c_str());
    const bool ok = run_online(model.get(), ctx_student.get(), ctx_teacher.get(), params, st);

    if (ok) {
        const double ppl = st.nll.count > 0 ? std::exp(st.nll.nll / st.nll.count) : 0.0;
        st.jsonl << "{\"event\":\"final\",\"count\":" << st.nll.count << ",\"ppl\":" << ppl << "}\n";
        st.jsonl.flush();
        LOG_INF("final: count=%lld ppl=%.6f\n", (long long) st.nll.count, ppl);
    }

    qwen35_gdn_cuda_event_free(st.teacher_done_event);
    ctx_teacher.reset();
    ctx_student.reset();
    model.reset();
    llama_backend_free();
    return ok ? 0 : 1;
}
