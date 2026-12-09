// NeDO inference driver: the Python/torch glue of nedo/solver/solver.py (CPU branch, DAT + reuse_contacts)
// rewritten in C++ around the Warp 1.18.0 generated CPU kernels, plus the learned optimizer network.
#pragma once
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

// same configuration as the generated modules
#ifndef WP_NO_BFLOAT16
#define WP_NO_BFLOAT16
#endif
#ifndef WP_TILE_BLOCK_DIM
#define WP_TILE_BLOCK_DIM 1
#endif
#include "builtin.h"

struct Npz;
using vec3 = wp::vec3;

// Persistent worker pool. for_each(n, f) runs f(0..n-1) on the workers and the caller, then joins.
class Pool {
public:
    explicit Pool(int threads);
    ~Pool();
    int size() const { return int(workers_.size()) + 1; }
    void for_each(int n, const std::function<void(int)>& f);

private:
    void work();
    std::vector<std::thread> workers_;
    std::mutex m_;
    std::condition_variable cv_, done_cv_;
    const std::function<void(int)>* job_ = nullptr;
    int job_n_ = 0;
    std::atomic<int> next_{0}, pending_{0};
    std::atomic<uint64_t> gen_{0};
    bool stop_ = false;
};

struct Pairs {
    std::vector<int32_t> vt_v, vt_f, ee_a, ee_b;
};

struct History {
    std::vector<vec3> last_gradient, last_update;
    float log_scale[3];
};

// Hand-written LearnedOptimizer.forward (nedo/nn/network.py), width W, depth 1.
struct Network {
    int W = 0;
    // Linear weights stored transposed [in][out] so the inner loop runs over contiguous outputs.
    std::vector<float> enc0, enc0_b, enc2, enc2_b, n1_w, n1_b, proj, proj_b, n2_w, n2_b, mlp0, mlp0_b, mlp2, mlp2_b,
        out_w, out_b, dir0, dir0_b, dir2, dir2_b, sc0, sc0_b, sc2, sc2_b;
    double initial_scale = 1e-4;
    std::vector<float> h, n1, dir;  // per-vertex scratch: hidden, LN1 output, direction
    std::vector<double> pooled_parts;

    void load(const Npz& z);
    // gradient -> update; hist.last_gradient := masked gradient, log_scale_out = new log scale.
    void forward(Pool& pool, int nv, const vec3* gradient, const uint8_t* pinned, const int32_t* row_ptr,
                 const int32_t* neighbors, History& hist, vec3* update, float log_scale_out[3]);
};

struct Solver {
    // model (permuted, as after infer.reorder_scene + ModelBuilder)
    int nv = 0, nf = 0, ne = 0, nh = 0, ns = 0;
    std::vector<int32_t> faces, edges, hinges;
    std::vector<float> mass, dm, area, bend_w;
    std::vector<uint8_t> pinned;
    std::vector<int64_t> vt_filter, ee_filter;
    std::vector<int32_t> vt_foff, ee_foff;  // empty = no filter (hash._filter_offsets returned None)
    std::vector<int32_t> graph_nbr, graph_row;
    std::vector<int64_t> stitch_idx;
    std::vector<float> stitch_ratio;
    // body
    int nbv = 0, nbf = 0, body_frames_n = 0, body_components = 1;
    std::vector<int32_t> body_faces;
    std::vector<float> body_frames;
    std::vector<double> body_times;
    uint64_t mesh = 0;                    // single component: merged mesh, _closest
    std::vector<uint64_t> comp_meshes;    // several components: one mesh each, _component_contacts
    std::vector<std::vector<int32_t>> comp_faces;
    std::vector<char> shapes;             // BodyShape[components] (layout from kernels_gen.h)
    std::vector<vec3> mesh_points;
    // scalars
    double dt = 1.0 / 300, gravity = 9.81, damping_rate = 0, body_radius = 0, body_k = 0, cloth_radius = 0,
           cloth_k = 0, friction = 0, cloth_friction = 0, friction_eps = 0, tri_ke = 0, bulk = 0, slope = 0,
           edge_eps = 0, query_radius = 0, dat_gamma = 0.85, max_log_scale = 0, stitch_stiffness = 0;
    int iterations = 5, init_mode = 1, steps = 0;

    Network net;
    Pool* pool = nullptr;

    // state
    std::vector<vec3> positions, velocity, prev_velocity, candidate, inertial, target;
    bool has_prev = false, has_history = false, has_snapshot = false;
    History hist;
    std::vector<vec3> snap_ref;
    Pairs snap;
    int frame = 0;

    // scratch
    std::vector<vec3> body_points, body_disp, body_normals, body_bary, gradient, update, proposal, tmp;
    std::vector<int64_t> body_ids;
    // browser frames: original vertex order (scene pack: inv_perm, orig faces), save stride
    std::vector<int32_t> inv_perm, orig_faces;
    int save_stride = 12;
    std::vector<float> body_clear;
    std::vector<vec3> disp, vert_bounds, face_bounds, edge_bounds;
    std::vector<float> fractions;
    std::vector<wp::vec4> face_spheres, edge_spheres;
    int vt_cap = 256, ee_cap = 512;
    std::vector<int32_t> grid_keys, grid_offsets, grid_order, targets, counts;
    std::vector<vec3> lo, hi;

    // timing (seconds, accumulated) per phase
    double t_body = 0, t_predict = 0, t_detect = 0, t_project = 0, t_gradient = 0, t_network = 0;
    int n_detect = 0, n_project = 0;

    void load(const Npz& scene, const Npz* weights = nullptr);  // weights default: net.* inside the scene file
    void body_at(int frame_index, std::vector<vec3>& out) const;  // scene.body_at(frame * dt)

    // phases (each mirrors one Python call; outputs in the scratch/state members)
    void body_query(const vec3* cand, const vec3* body_next, const vec3* body_current);
    void predict();
    void detect(const vec3* reference);
    bool project(const vec3* proposed, const vec3* current, vec3* out);  // returns needs_refresh[0]
    void compute_gradient(const vec3* cand, const vec3* inertial, const vec3* current, vec3* out);
    void network(const vec3* grad, vec3* update_out, float log_scale_out[3]);

    void reset_history();
    void step(const vec3* body_current, const vec3* body_next);

    template <int N, class A>
    void launch(void (*fn)(wp::launch_bounds_t<N>*, A*, size_t, size_t), const uint32_t (&shape)[N], A& args);
    template <class A>
    void launch(void (*fn)(wp::launch_bounds_t<1>*, A*, size_t, size_t), size_t dim, A& args) {
        const uint32_t shape[1] = {uint32_t(dim)};
        launch(fn, shape, args);
    }

private:
    void query_slot(bool vt, const vec3* x);
};
