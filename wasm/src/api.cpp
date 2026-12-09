// Thin C API over Solver for the browser runtime (web/nedo-worker.js). One runtime instance per module.
//   nedo_load_weights(ptr, n)        takes ownership of a malloc'd NDW1 buffer
//   nedo_load_scene(ptr, n, steps)   takes ownership of a malloc'd scene pack; steps <= 0: the scene's own count
//   nedo_reset(threads)              fresh solver at step 0 (reuses the parsed scene/weights); 0 = ok
//   nedo_step()                      one solver step; 0 = ok
//   nedo_info(int32* out8)           nv, nbv, clothFaces, bodyFaces, totalSteps, saveStride, frame, threads
//   nedo_dt()                        simulation dt (seconds)
//   nedo_cloth(), nedo_body()        float32 positions (original vertex order) of the current frame
//   nedo_cloth0()                    float32 step-0 cloth positions (original order)
//   nedo_cloth_faces(), nedo_body_faces()   int32 triangles
//   nedo_import_obj(...)             garment OBJ on the loaded scene's body (src/import.cpp); nedo_report() JSON
//   nedo_error()                     last error message
#include <cstdlib>
#include <memory>
#include <string>

#include "import.h"
#include "nedo.h"
#include "npz.h"

namespace {
std::unique_ptr<Npz> g_weights, g_scene, g_custom;  // g_custom: imported garment on g_scene's body
const Npz* g_active = nullptr;
std::string g_report;
std::unique_ptr<Pool> g_pool;
std::unique_ptr<Solver> g_solver;
int g_threads = 0, g_steps = 0;
std::string g_error;
std::vector<float> g_cloth, g_body, g_cloth0;
std::vector<vec3> g_body_frame;

std::vector<uint8_t> take(uint8_t* p, size_t n) {
    std::vector<uint8_t> v(p, p + n);
    free(p);
    return v;
}

template <class F> int guard(F f) {
    try {
        f();
        return 0;
    } catch (const std::bad_alloc&) {
        g_error = "OutOfMemory";
    } catch (const std::exception& e) {
        g_error = e.what();
    }
    return 1;
}

void unpermute(const std::vector<vec3>& x) {
    const Solver& s = *g_solver;
    g_cloth.resize(size_t(s.nv) * 3);
    for (int i = 0; i < s.nv; ++i) {
        const vec3& p = x[s.inv_perm.empty() ? i : s.inv_perm[i]];
        for (int c = 0; c < 3; ++c) g_cloth[size_t(i) * 3 + c] = p[c];
    }
}
}  // namespace

extern "C" {

int nedo_load_weights(uint8_t* p, size_t n) {
    return guard([&] { g_weights = std::make_unique<Npz>(take(p, n)); });
}

int nedo_load_scene(uint8_t* p, size_t n, int steps) {
    return guard([&] {
        g_solver.reset();
        g_custom.reset();
        g_scene = std::make_unique<Npz>(take(p, n));
        g_active = g_scene.get();
        g_steps = steps;
    });
}

int nedo_reset(int threads) {
    return guard([&] {
        if (!g_active || !g_weights) throw std::runtime_error("scene or weights not loaded");
#if defined(__EMSCRIPTEN__) && !defined(__EMSCRIPTEN_PTHREADS__)
        threads = 1;  // single-thread build (no SharedArrayBuffer): Pool must not start std::threads
#endif
        if (!g_pool || threads != g_threads) {
            g_pool.reset();
            g_pool = std::make_unique<Pool>(threads);
            g_threads = threads;
        }
        g_solver.reset();
        auto s = std::make_unique<Solver>();
        s->pool = g_pool.get();
        s->load(*g_active, g_weights.get());
        if (g_steps > 0 && g_steps < s->steps) s->steps = g_steps;
        g_solver = std::move(s);
        unpermute(g_solver->positions);
        g_cloth0 = g_cloth;
        g_solver->body_at(0, g_body_frame);
    });
}

// garment OBJ (takes ownership of the malloc'd text) on the loaded scene's body and motion; report: nedo_report()
int nedo_import_obj(uint8_t* p, size_t n, double scale, double ox, double oy, double oz, double weld, int max_vertices) {
    std::vector<uint8_t> text = take(p, n);
    return guard([&] {
        if (!g_scene) throw std::runtime_error("load a scene pack for the body first");
        ImportOptions o;
        o.scale = scale;
        o.offset[0] = ox, o.offset[1] = oy, o.offset[2] = oz;
        o.weld = weld;
        if (max_vertices > 0) o.max_vertices = max_vertices;
        g_solver.reset();
        ImportResult r = import_garment(reinterpret_cast<const char*>(text.data()), text.size(), *g_scene, o);
        g_report = r.json();
        g_custom = std::move(r.pack);
        g_active = g_custom.get();
    });
}

const char* nedo_report() { return g_report.c_str(); }

int nedo_step() {
    return guard([&] {
        Solver& s = *g_solver;
        std::vector<vec3> next;
        s.body_at(s.frame + 1, next);
        s.step(g_body_frame.data(), next.data());
        g_body_frame.swap(next);
    });
}

void nedo_info(int32_t* out) {
    const Solver& s = *g_solver;
    int faces = s.orig_faces.empty() ? s.nf : int(s.orig_faces.size() / 3);
    int32_t v[8] = {s.nv, s.nbv, faces, s.nbf, s.steps, s.save_stride, s.frame, g_threads};
    for (int i = 0; i < 8; ++i) out[i] = v[i];
}

double nedo_dt() { return g_solver->dt; }

const float* nedo_cloth() {
    unpermute(g_solver->positions);
    return g_cloth.data();
}

const float* nedo_cloth0() { return g_cloth0.data(); }

const float* nedo_body() {
    g_body.resize(g_body_frame.size() * 3);
    for (size_t i = 0; i < g_body_frame.size(); ++i)
        for (int c = 0; c < 3; ++c) g_body[i * 3 + c] = g_body_frame[i][c];
    return g_body.data();
}

const int32_t* nedo_cloth_faces() {
    const Solver& s = *g_solver;
    return s.orig_faces.empty() ? s.faces.data() : s.orig_faces.data();
}

const int32_t* nedo_body_faces() { return g_solver->body_faces.data(); }

const char* nedo_error() { return g_error.c_str(); }

// seconds since nedo_reset: body, predict, detect, project, gradient, network (for diagnosing browser speed)
void nedo_timers(double* out) {
    const Solver& s = *g_solver;
    double v[6] = {s.t_body, s.t_predict, s.t_detect, s.t_project, s.t_gradient, s.t_network};
    for (int i = 0; i < 6; ++i) out[i] = v[i];
}
}
