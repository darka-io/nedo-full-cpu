#include "nedo.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>

#include "kernels_gen.h"
#include "npz.h"

#include "warp.h"  // wp_mesh_create_host / wp_mesh_refit_host (Warp native mesh.cpp: BVH mesh, id = Mesh*)

static constexpr size_t MIN_ROWS_PER_THREAD = 2048;  // nedo/cpu_parallel.py
static constexpr int GRID = 64;

using clk = std::chrono::steady_clock;
static double since(clk::time_point t) { return std::chrono::duration<double>(clk::now() - t).count(); }

// ---------------------------------------------------------------- pool

Pool::Pool(int threads) {
    for (int i = 1; i < threads; ++i) workers_.emplace_back([this] { work(); });
}

Pool::~Pool() {
    {
        std::lock_guard<std::mutex> lk(m_);
        stop_ = true;
        gen_++;
    }
    cv_.notify_all();
    for (auto& t : workers_) t.join();
}

void Pool::work() {
    uint64_t seen = 0;
    for (;;) {
        // spin briefly (launches come back-to-back), then sleep
        for (int spin = 0; spin < 20000 && gen_.load(std::memory_order_acquire) == seen; ++spin) {
#if defined(__x86_64__)
            __builtin_ia32_pause();
#endif
        }
        const std::function<void(int)>* f;
        int n;
        {
            std::unique_lock<std::mutex> lk(m_);
            cv_.wait(lk, [&] { return gen_.load() != seen; });
            seen = gen_.load();
            if (stop_) return;
            f = job_;
            n = job_n_;
        }
        for (int i = next_.fetch_add(1); i < n; i = next_.fetch_add(1)) (*f)(i);
        if (pending_.fetch_sub(1) == 1) {
            std::lock_guard<std::mutex> lk(m_);
            done_cv_.notify_one();
        }
    }
}

void Pool::for_each(int n, const std::function<void(int)>& f) {
    if (workers_.empty() || n <= 1) {
        for (int i = 0; i < n; ++i) f(i);
        return;
    }
    {
        std::lock_guard<std::mutex> lk(m_);
        job_ = &f;
        job_n_ = n;
        next_.store(0);
        pending_.store(int(workers_.size()) + 1);
        gen_++;
    }
    cv_.notify_all();
    for (int i = next_.fetch_add(1); i < n; i = next_.fetch_add(1)) f(i);
    if (pending_.fetch_sub(1) != 1) {
        std::unique_lock<std::mutex> lk(m_);
        done_cv_.wait(lk, [&] { return pending_.load() == 0; });
    }
}

// ---------------------------------------------------------------- launch helpers

template <int N, class A>
void Solver::launch(void (*fn)(wp::launch_bounds_t<N>*, A*, size_t, size_t), const uint32_t (&shape)[N], A& args) {
    wp::launch_bounds_t<N> b{};
    size_t dim = 1;
    for (int i = 0; i < N; ++i) dim *= (b.shape[i] = shape[i]);
    if (dim == 0) return;
    b.size = dim;
    b.coord_mult = 1;
    // same split as cpu_parallel.invoke: parts = min(threads, rows // 2048) contiguous ranges
    size_t parts = std::min<size_t>(pool ? pool->size() : 1, dim / MIN_ROWS_PER_THREAD);
    if (parts < 2) {
        fn(&b, &args, 0, dim);
        return;
    }
    size_t step = (dim + parts - 1) / parts;
    pool->for_each(int((dim + step - 1) / step), [&](int i) {
        size_t s = size_t(i) * step;
        fn(&b, &args, s, std::min(s + step, dim));
    });
}

template <class T> static wp::array_t<T> arr(const T* p, int n) { return wp::array_t<T>(const_cast<T*>(p), n); }
template <class T> static wp::array_t<T> arr(const std::vector<T>& v) { return arr(v.data(), int(v.size())); }
template <class T> static wp::array_t<T> arr2(const T* p, int a, int b) {
    return wp::array_t<T>(const_cast<T*>(p), a, b);
}

// ---------------------------------------------------------------- loading

template <class T> static std::vector<T> vec(const Npz& z, const std::string& k) {
    const NpyArray& a = z[k];
    std::vector<T> out(a.count());
    if (a.itemsize == sizeof(T)) {
        if (out.size()) memcpy(out.data(), a.data, a.nbytes());
    } else if (a.kind() == 'i' && a.itemsize == 8) {  // int64 -> int32 etc.
        const int64_t* s = a.as<int64_t>();
        for (size_t i = 0; i < out.size(); ++i) out[i] = T(s[i]);
    } else if (a.kind() == 'i' && a.itemsize == 4) {
        const int32_t* s = a.as<int32_t>();
        for (size_t i = 0; i < out.size(); ++i) out[i] = T(s[i]);
    } else {
        throw std::runtime_error("unsupported conversion for " + k + " " + a.descr);
    }
    return out;
}

static std::vector<vec3> vec3s(const Npz& z, const std::string& k) {
    const NpyArray& a = z[k];
    if (a.descr != "<f4" || a.count() % 3) throw std::runtime_error(k + ": expected float32 (..., 3)");
    std::vector<vec3> out(a.count() / 3);
    memcpy(out.data(), a.data, a.nbytes());
    return out;
}

// tiny parser for the flat scalars JSON written by tools/ref_trace.py
static double json_num(const std::string& js, const std::string& key) {
    size_t p = js.find("\"" + key + "\"");
    if (p == std::string::npos) throw std::runtime_error("scalar missing: " + key);
    p = js.find(':', p) + 1;
    while (js[p] == ' ') ++p;
    if (js.compare(p, 4, "null") == 0) return NAN;
    return std::stod(js.substr(p));
}

void Solver::load(const Npz& z, const Npz* weights) {
    const NpyArray& sj = z["scalars_json"];
    std::string js(reinterpret_cast<const char*>(sj.data), sj.count());
    dt = json_num(js, "dt");
    gravity = json_num(js, "gravity");
    damping_rate = json_num(js, "damping_rate");
    body_radius = json_num(js, "body_radius");
    body_k = json_num(js, "body_k");
    cloth_radius = json_num(js, "cloth_radius");
    cloth_k = json_num(js, "cloth_k");
    friction = json_num(js, "friction");
    cloth_friction = json_num(js, "cloth_friction");
    friction_eps = json_num(js, "friction_eps");
    tri_ke = json_num(js, "tri_ke");
    bulk = json_num(js, "bulk");
    slope = json_num(js, "slope");
    edge_eps = json_num(js, "edge_eps");
    query_radius = json_num(js, "query_radius");
    dat_gamma = json_num(js, "dat_gamma");
    max_log_scale = json_num(js, "max_log_scale");
    stitch_stiffness = json_num(js, "stitch_stiffness");
    iterations = int(json_num(js, "iterations"));
    init_mode = int(json_num(js, "init_mode"));
    steps = int(json_num(js, "steps"));
    body_components = int(json_num(js, "body_components"));

    positions = vec3s(z, "positions");
    velocity = vec3s(z, "velocity");
    nv = int(positions.size());
    faces = vec<int32_t>(z, "faces");
    edges = vec<int32_t>(z, "edges");
    hinges = vec<int32_t>(z, "bending_indices");
    nf = int(faces.size() / 3);
    ne = int(edges.size() / 2);
    nh = int(hinges.size() / 4);
    mass = vec<float>(z, "vertex_mass");
    dm = vec<float>(z, "dm_inverse");
    area = vec<float>(z, "face_area");
    bend_w = vec<float>(z, "bending_weight");
    pinned = vec<uint8_t>(z, "pinned");
    vt_filter = vec<int64_t>(z, "vt_filter");
    ee_filter = vec<int64_t>(z, "ee_filter");
    if (z["vt_filter_offsets"].count() > 1) vt_foff = vec<int32_t>(z, "vt_filter_offsets");
    if (z["ee_filter_offsets"].count() > 1) ee_foff = vec<int32_t>(z, "ee_filter_offsets");
    graph_nbr = vec<int32_t>(z, "graph_neighbors");
    graph_row = vec<int32_t>(z, "graph_row_ptr");
    stitch_idx = vec<int64_t>(z, "stitch_indices");
    stitch_ratio = vec<float>(z, "stitch_ratios");
    ns = int(stitch_ratio.size());
    body_faces = vec<int32_t>(z, "body_faces");
    nbf = int(body_faces.size() / 3);
    const NpyArray& bf = z["body_frames"];
    body_frames_n = int(bf.shape[0]);
    nbv = int(bf.shape[1]);
    body_frames = vec<float>(z, "body_frames");
    body_times = vec<double>(z, "body_times");
    if (body_components > 1)
        for (int c = 0; c < body_components; ++c) comp_faces.push_back(vec<int32_t>(z, "body_component_" + std::to_string(c)));
    net.load(weights ? *weights : z);
    if (z.has("inv_perm")) inv_perm = vec<int32_t>(z, "inv_perm");
    if (z.has("orig_faces")) orig_faces = vec<int32_t>(z, "orig_faces");
    if (z.has("save_stride")) save_stride = vec<int32_t>(z, "save_stride")[0];
    net.initial_scale = json_num(js, "initial_scale");

    for (auto* v : {&candidate, &inertial, &target, &body_bary, &gradient, &update, &proposal, &tmp, &disp})
        v->resize(nv);
    for (auto* v : {&body_points, &body_disp, &body_normals}) v->resize(size_t(nv) * body_components);
    body_ids.resize(nv);
    body_clear.resize(nv);
    vert_bounds.resize(size_t(nv) * 2);
    face_bounds.resize(size_t(nf) * 2);
    edge_bounds.resize(size_t(ne) * 2);
    fractions.resize(nv);
    face_spheres.resize(nf);
    edge_spheres.resize(ne);
}

// scene.body_at: index from searchsorted(times, t, right) - 1, torch.lerp between frames
void Solver::body_at(int frame_index, std::vector<vec3>& out) const {
    out.resize(nbv);
    const vec3* frames = reinterpret_cast<const vec3*>(body_frames.data());
    if (body_frames_n == 1) {
        std::copy(frames, frames + nbv, out.begin());
        return;
    }
    double t = body_times[0] + frame_index * dt;
    int idx = int(std::upper_bound(body_times.begin(), body_times.end(), t) - body_times.begin()) - 1;
    idx = std::min(std::max(idx, 0), body_frames_n - 2);
    double span = body_times[idx + 1] - body_times[idx];
    double fr = span <= 0.0 ? 0.0 : std::min(std::max((t - body_times[idx]) / span, 0.0), 1.0);
    float w = float(fr);
    const vec3* a = frames + size_t(idx) * nbv;
    const vec3* b = a + nbv;
    for (int i = 0; i < nbv; ++i)
        for (int c = 0; c < 3; ++c) {  // ATen lerp: w < 0.5 ? a + w*(b-a) : b - (b-a)*(1-w)
            float d = b[i][c] - a[i][c];
            out[i][c] = w < 0.5f ? a[i][c] + w * d : b[i][c] - d * (1.0f - w);
        }
}

// ---------------------------------------------------------------- phases

// BodyContactQuery.query. One component: _closest on the merged mesh. Several: _component_contacts over one mesh
// per component (query_components); the merged-mesh _closest result is unused by the solver then, so it is skipped,
// as are the per-component bounds (query() passes no bounds, so culling is off).
void Solver::body_query(const vec3* cand, const vec3* body_next, const vec3* body_current) {
    auto t0 = clk::now();
    const int C = body_components;
    if (mesh_points.empty()) {
        mesh_points.assign(body_next, body_next + nbv);
        auto create = [&](const std::vector<int32_t>& f) {
            uint64_t id = wp_mesh_create_host(arr(mesh_points), wp::array_t<vec3>(), arr(f.data(), int(f.size())), nbv,
                                              int(f.size() / 3), 0, BVH_CONSTRUCTOR_SAH, nullptr, 4);
            if (!id) throw std::runtime_error("mesh create failed");
            return id;
        };
        if (C == 1) {
            mesh = create(body_faces);
        } else {
            shapes.resize(sizeof(BodyShape) * C);
            BodyShape* sh = reinterpret_cast<BodyShape*>(shapes.data());
            for (int c = 0; c < C; ++c) {
                comp_meshes.push_back(create(comp_faces[c]));
                sh[c].mesh = comp_meshes[c];
                sh[c].faces = arr2(comp_faces[c].data(), int(comp_faces[c].size() / 3), 3);
            }
        }
    } else {
        std::copy(body_next, body_next + nbv, mesh_points.begin());
        if (C == 1) wp_mesh_refit_host(mesh);
        for (uint64_t m : comp_meshes) wp_mesh_refit_host(m);
    }
    if (C == 1) {
        args__closest a{};
        a.candidate = arr(cand, nv);
        a.current = arr(body_current, nbv);
        a.next = arr(body_next, nbv);
        a.faces = arr2(body_faces.data(), nbf, 3);
        a.mesh = mesh;
        a.max_dist = 1.0e8f;
        a.points = arr(body_points);
        a.motion = arr(body_disp);
        a.ids = arr(body_ids);
        a.bary = arr(body_bary);
        a.normals = arr(body_normals);
        a.clearance = arr(body_clear);
        launch(run__closest, nv, a);
    } else {
        args__component_contacts a{};
        a.candidate = arr2(cand, 1, nv);
        a.current = arr2(body_current, 1, nbv);
        a.next = arr2(body_next, 1, nbv);
        a.shapes = arr(reinterpret_cast<const BodyShape*>(shapes.data()), C);
        a.shape_count = C;
        a.max_dist = 1.0e8f;
        a.bounds_lo = arr2<float>(nullptr, 0, 3);
        a.bounds_hi = arr2<float>(nullptr, 0, 3);
        a.cull_radius = 0.0f;
        a.prev_faces = wp::array_t<wp::int32>(nullptr, 0, 0, 0);
        a.points = wp::array_t<vec3>(body_points.data(), 1, nv, C);
        a.motion = wp::array_t<vec3>(body_disp.data(), 1, nv, C);
        a.normals = wp::array_t<vec3>(body_normals.data(), 1, nv, C);
        const uint32_t shape[3] = {1u, uint32_t(nv), uint32_t(C)};
        launch(run__component_contacts, shape, a);
    }
    t_body += since(t0);
}

void Solver::predict() {
    auto t0 = clk::now();
    double damping = damping_rate != 0.0 ? std::exp(-damping_rate * dt) : 1.0;
    double gravity_step = gravity * (dt * dt);
    args__predict_step a{};
    a.positions = arr(positions);
    a.velocity = arr(velocity);
    a.previous_velocity = arr(has_prev ? prev_velocity : velocity);
    a.vel_scale = float(dt * damping);
    a.dt = float(dt);
    a.gravity_step = float(gravity_step);
    a.mode = init_mode;
    a.inertial = arr(inertial);
    a.target = arr((init_mode == 0 || gravity_step == 0.0) ? inertial : target);
    launch(run__predict_step, nv, a);
    t_predict += since(t0);
}

static int next_pow2(int n) {
    int p = 1;
    while (p < n) p <<= 1;
    return p;
}

// hash_cpu.build_grid + query_rows + Detector capacity growth + hash_cpu.pack, for one slot (VT or EE)
void Solver::query_slot(bool vt, const vec3* x) {
    const int k = vt ? 3 : 2;
    const int32_t* prims = vt ? faces.data() : edges.data();
    const int n = vt ? nf : ne;
    const int rows = vt ? nv : ne;
    Pairs& out = snap;
    auto& src = vt ? out.vt_v : out.ee_a;
    auto& dst = vt ? out.vt_f : out.ee_b;
    src.clear();
    dst.clear();
    if (!n) return;

    // build_grid (float32 throughout, like the torch ops)
    lo.resize(n);
    hi.resize(n);
    float extent = 0.0f;
    for (int p = 0; p < n; ++p) {
        vec3 l = x[prims[p * k]], h = l;
        for (int j = 1; j < k; ++j) {
            const vec3& q = x[prims[p * k + j]];
            for (int c = 0; c < 3; ++c) {
                l[c] = std::min(l[c], q[c]);
                h[c] = std::max(h[c], q[c]);
            }
        }
        lo[p] = l;
        hi[p] = h;
        for (int c = 0; c < 3; ++c) extent = std::max(extent, h[c] - l[c]);
    }
    float bound = vt ? extent * 0.5f : extent;
    float cell = (float(query_radius) + bound) * float(1.001) + float(1e-6);
    grid_keys.resize(n);
    grid_offsets.assign(GRID * GRID * GRID + 1, 0);
    for (int p = 0; p < n; ++p) {
        int kk[3];
        for (int c = 0; c < 3; ++c) {
            float center = (lo[p][c] + hi[p][c]) * 0.5f;
            kk[c] = int32_t(std::floor(center / cell)) & (GRID - 1);
        }
        grid_keys[p] = kk[0] + GRID * kk[1] + GRID * GRID * kk[2];
        grid_offsets[grid_keys[p] + 1]++;
    }
    for (int c = 0; c < GRID * GRID * GRID; ++c) grid_offsets[c + 1] += grid_offsets[c];
    // stable argsort of keys == counting sort
    grid_order.resize(n);
    {
        std::vector<int32_t> fill(grid_offsets.begin(), grid_offsets.end() - 1);
        for (int p = 0; p < n; ++p) grid_order[fill[grid_keys[p]]++] = p;
    }

    const auto& foff = vt ? vt_foff : ee_foff;
    const auto& filt = vt ? vt_filter : ee_filter;
    static int32_t zero32 = 0;
    int& cap = vt ? vt_cap : ee_cap;
    for (;;) {
        targets.resize(size_t(rows) * cap);
        counts.resize(rows);
        args_query_rows a{};
        a.x = arr(x, nv);
        a.order = arr(grid_order);
        a.keys = arr(grid_keys);
        a.offsets = arr(grid_offsets);
        a.prims = arr2(prims, n, k);
        a.filters = foff.empty() ? wp::array_t<wp::int64>(nullptr, 0) : arr(filt);
        a.filter_offsets = foff.empty() ? arr(&zero32, 1) : arr(foff);
        a.targets = arr2(targets.data(), rows, cap);
        a.counts = arr(counts);
        a.cell = cell;
        a.radius = float(query_radius);
        a.eps = float(edge_eps);
        a.n = n;
        a.cap = cap;
        a.vertex_triangle = vt ? 1 : 0;
        a.use_filter = foff.empty() ? 0 : 1;
        a.row_offset = 0;
        launch(run_query_rows, rows, a);
        int mx = *std::max_element(counts.begin(), counts.end());
        if (mx <= cap) break;
        cap = next_pow2(mx);
    }
    // pack (EE canonicalized to (min, max))
    size_t total = 0;
    for (int r = 0; r < rows; ++r) total += counts[r];
    src.resize(total);
    dst.resize(total);
    size_t o = 0;
    for (int r = 0; r < rows; ++r)
        for (int s = 0; s < counts[r]; ++s, ++o) {
            int32_t t = targets[size_t(r) * cap + s];
            src[o] = vt ? r : std::min(r, t);
            dst[o] = vt ? t : std::max(r, t);
        }
}

void Solver::detect(const vec3* reference) {
    auto t0 = clk::now();
    snap_ref.assign(reference, reference + nv);
    query_slot(true, snap_ref.data());
    query_slot(false, snap_ref.data());
    has_snapshot = true;
    n_detect++;
    t_detect += since(t0);
}

bool Solver::project(const vec3* proposed, const vec3* current, vec3* out) {
    auto t0 = clk::now();
    int32_t refresh[1] = {0};
    int32_t empty_counts = 0;
    const int vt_n = int(snap.vt_v.size()), ee_n = int(snap.ee_a.size());
    {
        args__init_projection a{};
        a.proposed = arr(proposed, nv);
        a.origin = arr(current, nv);
        a.displacement = arr(disp);
        a.vert_bounds = arr2(vert_bounds.data(), nv, 2);
        a.fractions = arr(fractions);
        a.refresh = arr(refresh, 1);
        launch(run__init_projection, nv, a);
    }
    if (vt_n || ee_n) {
        args__build_prim_bounds a{};
        a.origin = arr(current, nv);
        a.displacement = arr(disp);
        a.faces = arr2(faces.data(), nf, 3);
        a.edges = arr2(edges.data(), ne, 2);
        a.face_bounds = vt_n ? arr2(face_bounds.data(), nf, 2) : arr2<vec3>(nullptr, 0, 2);
        a.edge_bounds = ee_n ? arr2(edge_bounds.data(), ne, 2) : arr2<vec3>(nullptr, 0, 2);
        launch(run__build_prim_bounds, std::max(vt_n ? nf : 0, ee_n ? ne : 0), a);
    }
    if (vt_n) {
        args__vt_truncate a{};
        a.origin = arr(current, nv);
        a.displacement = arr(disp);
        a.vert_bounds = arr2(vert_bounds.data(), nv, 2);
        a.face_bounds = arr2(face_bounds.data(), nf, 2);
        a.faces = arr2(faces.data(), nf, 3);
        a.vertex_ids = arr(snap.vt_v);
        a.face_ids = arr(snap.vt_f);
        a.pair_counts = arr(&empty_counts, 0);
        a.stride = vt_n;
        a.gamma = float(dat_gamma);
        a.fractions = arr(fractions);
        launch(run__vt_truncate, vt_n, a);
    }
    if (ee_n) {
        args__ee_truncate a{};
        a.origin = arr(current, nv);
        a.displacement = arr(disp);
        a.edge_bounds = arr2(edge_bounds.data(), ne, 2);
        a.edges = arr2(edges.data(), ne, 2);
        a.edge_a = arr(snap.ee_a);
        a.edge_b = arr(snap.ee_b);
        a.pair_counts = arr(&empty_counts, 0);
        a.stride = ee_n;
        a.gamma = float(dat_gamma);
        a.fractions = arr(fractions);
        launch(run__ee_truncate, ee_n, a);
    }
    {
        double radius = dat_gamma * query_radius * 0.5;
        args__apply_truncation a{};
        a.reference = arr(snap_ref);
        a.current = arr(current, nv);
        a.displacement = arr(disp);
        a.fractions = arr(fractions);
        a.radius = float(radius);
        a.positions = arr(out, nv);
        a.refresh_radius = float(radius * (1 - 1e-6));
        a.moved_start = -1;
        a.refresh = arr(refresh, 1);
        launch(run__apply_truncation, nv, a);
    }
    n_project++;
    t_project += since(t0);
    return refresh[0] != 0;
}

void Solver::compute_gradient(const vec3* x, const vec3* inert, const vec3* current, vec3* out) {
    auto t0 = clk::now();
    const float eps = float(friction_eps * dt);
    {
        args_vertex_gradient a{};
        a.x = arr(x, nv);
        a.inertial = arr(inert, nv);
        a.current = arr(current, nv);
        a.mass = arr(mass);
        a.dt = float(dt);
        a.gravity = float(gravity);
        a.points = arr2(body_points.data(), nv, body_components);
        a.body_displacement = arr2(body_disp.data(), nv, body_components);
        a.normals = arr2(body_normals.data(), nv, body_components);
        a.body_radius = float(body_radius);
        a.body_stiffness = float(body_k);
        a.friction = float(friction);
        a.epsilon = eps;
        a.gradient = arr(out, nv);
        launch(run_vertex_gradient, nv, a);
    }
    {
        args_elasticity_gradient a{};
        a.x = arr(x, nv);
        a.faces = arr2(faces.data(), nf, 3);
        a.dm = wp::array_t<float>(dm.data(), nf, 2, 2);
        a.area = arr(area);
        a.hinges = arr2(hinges.data(), nh, 4);
        a.bending_weight = arr(bend_w);
        a.mu = float(tri_ke);
        a.bulk = float(bulk);
        a.slope = float(slope);
        a.gradient = arr(out, nv);
        launch(run_elasticity_gradient, std::max(nf, nh), a);
    }
    const int vt_n = int(snap.vt_v.size()), ee_n = int(snap.ee_a.size());
    int32_t empty_counts = 0;
    if (cloth_k != 0.0) {
        if (vt_n || ee_n) {
            args_build_primitive_spheres a{};
            a.x = arr(x, nv);
            a.faces = arr2(faces.data(), nf, 3);
            a.edges = arr2(edges.data(), ne, 2);
            a.face_spheres = vt_n ? arr(face_spheres) : arr<wp::vec4>(nullptr, 0);
            a.edge_spheres = ee_n ? arr(edge_spheres) : arr<wp::vec4>(nullptr, 0);
            launch(run_build_primitive_spheres, std::max(vt_n ? nf : 0, ee_n ? ne : 0), a);
        }
        if (vt_n) {
            args_cloth_vt_gradient a{};
            a.x = arr(x, nv);
            a.current = arr(current, nv);
            a.faces = arr2(faces.data(), nf, 3);
            a.face_spheres = arr(face_spheres);
            a.vertices = arr(snap.vt_v);
            a.face_ids = arr(snap.vt_f);
            a.radius = float(cloth_radius);
            a.stiffness = float(cloth_k);
            a.friction = float(cloth_friction);
            a.epsilon = eps;
            a.pair_counts = arr(&empty_counts, 0);
            a.stride = vt_n;
            a.gradient = arr(out, nv);
            launch(run_cloth_vt_gradient, vt_n, a);
        }
        if (ee_n) {
            args_cloth_ee_gradient a{};
            a.x = arr(x, nv);
            a.current = arr(current, nv);
            a.edges = arr2(edges.data(), ne, 2);
            a.edge_spheres = arr(edge_spheres);
            a.first_edges = arr(snap.ee_a);
            a.second_edges = arr(snap.ee_b);
            a.radius = float(cloth_radius);
            a.stiffness = float(cloth_k);
            a.friction = float(cloth_friction);
            a.epsilon = eps;
            a.edge_epsilon = float(edge_eps);
            a.pair_counts = arr(&empty_counts, 0);
            a.stride = ee_n;
            a.gradient = arr(out, nv);
            launch(run_cloth_ee_gradient, ee_n, a);
        }
    }
    if (ns) {
        args__stitch_constraints a{};
        a.x = arr(x, nv);
        a.indices = arr2(stitch_idx.data(), ns, 3);
        a.ratios = arr(stitch_ratio);
        a.stiffness = float(stitch_stiffness);
        a.ids = wp::array_t<wp::int64>(nullptr, 0);
        a.targets = wp::array_t<vec3>(nullptr, 0);
        a.attachment_stiffness = 0.0f;
        a.values = wp::array_t<float>(nullptr, 0);
        a.gradient = arr(out, nv);
        launch(run__stitch_constraints, ns, a);
    }
    t_gradient += since(t0);
}

void Solver::network(const vec3* grad, vec3* update_out, float log_scale_out[3]) {
    auto t0 = clk::now();
    net.forward(*pool, nv, grad, pinned.data(), graph_row.data(), graph_nbr.data(), hist, update_out, log_scale_out);
    t_network += since(t0);
}

void Solver::reset_history() {
    hist.last_gradient.assign(nv, vec3(0.0f));
    hist.last_update.assign(nv, vec3(0.0f));
    for (float& s : hist.log_scale) s = float(std::log(net.initial_scale));
    has_history = true;
}

// Solver.step (CPU branch): prepare, iterations x (gradient, network, evaluate_update/_truncate, accept), finish
void Solver::step(const vec3* body_current, const vec3* body_next) {
    body_query(positions.data(), body_next, body_current);
    if (!has_prev) {
        prev_velocity = velocity;
        has_prev = true;
    }
    predict();
    const bool target_is_inertial = init_mode == 0 || gravity * (dt * dt) == 0.0;
    if (!has_snapshot) detect(positions.data());
    if (!target_is_inertial) {
        candidate = positions;
        for (int i = 0; i < 8; ++i) {
            bool refresh = project(target.data(), candidate.data(), tmp.data());
            candidate.swap(tmp);
            if (!refresh) break;
            detect(candidate.data());
        }
    } else if (project(inertial.data(), positions.data(), candidate.data())) {
        detect(candidate.data());
    }
    if (!has_history) reset_history();

    for (int it = 0; it < iterations; ++it) {
        compute_gradient(candidate.data(), inertial.data(), positions.data(), gradient.data());
        float log_scale[3];
        network(gradient.data(), update.data(), log_scale);  // hist.last_gradient <- masked gradient
        for (int i = 0; i < nv; ++i) tmp[i] = candidate[i] + update[i];
        if (project(tmp.data(), candidate.data(), proposal.data())) detect(proposal.data());
        for (int i = 0; i < nv; ++i) hist.last_update[i] = proposal[i] - candidate[i];
        for (int c = 0; c < 3; ++c) hist.log_scale[c] = std::min(log_scale[c], float(max_log_scale));
        candidate.swap(proposal);
    }
    const float fdt = float(dt);
    prev_velocity.swap(velocity);
    for (int i = 0; i < nv; ++i) velocity[i] = (candidate[i] - positions[i]) / fdt;
    positions.swap(candidate);
    frame++;
}
