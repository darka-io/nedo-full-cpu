// Scene import (v1): a plain garment mesh (OBJ, no panels or stitches) on the body and motion of a loaded scene pack.
// Builds in memory what nedo/model.py (ModelBuilder), nedo/collision/topology.py (filters) and the solver's MeshGraph
// compute in Python, so the result loads like an exported pack. See IMPORTER.md.
#include "import.h"

#include <algorithm>
#include <cmath>
#include <map>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unordered_map>

namespace {

struct Mesh {
    std::vector<float> v;    // xyz
    std::vector<int32_t> f;  // triangles
};

// OBJ: "v x y z" and "f a b c ..." (a, a/t, a/t/n, a//n; negative = relative); polygons are fanned.
// strtod/strtol, not iostreams: keeps libc++ streams out of the .wasm
Mesh parse_obj(const char* p, size_t n) {
    Mesh m;
    std::string text(p, n);  // NUL-terminated copy for strtod
    const char* s = text.c_str();
    const char* end = s + n;
    std::vector<int32_t> poly;
    while (s < end) {
        const char* eol = static_cast<const char*>(memchr(s, '\n', size_t(end - s)));
        if (!eol) eol = end;
        if (eol - s >= 2 && (s[1] == ' ' || s[1] == '\t') && s[0] == 'v') {
            char* q;
            double x = strtod(s + 2, &q), y = strtod(q, &q), z = strtod(q, &q);
            if (q > eol) throw std::runtime_error("OBJ: bad vertex line");
            m.v.insert(m.v.end(), {float(x), float(y), float(z)});
        } else if (eol - s >= 2 && (s[1] == ' ' || s[1] == '\t') && s[0] == 'f') {
            poly.clear();
            const char* c = s + 2;
            for (;;) {
                while (c < eol && (*c == ' ' || *c == '\t' || *c == '\r')) ++c;
                if (c >= eol) break;
                char* q;
                long i = strtol(c, &q, 10);
                if (q == c) throw std::runtime_error("OBJ: bad face line");
                while (q < eol && *q != ' ' && *q != '\t' && *q != '\r') ++q;  // skip /t/n
                c = q;
                long nv = long(m.v.size() / 3);
                i = i < 0 ? nv + i : i - 1;
                if (i < 0 || i >= nv) throw std::runtime_error("OBJ: face index out of range");
                poly.push_back(int32_t(i));
            }
            for (size_t k = 2; k < poly.size(); ++k) m.f.insert(m.f.end(), {poly[0], poly[k - 1], poly[k]});
        }
        s = eol + 1;
    }
    if (m.f.empty()) throw std::runtime_error("OBJ: no faces");
    return m;
}

struct V3 {
    double x, y, z;
};
V3 sub(V3 a, V3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
V3 cross(V3 a, V3 b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
double dot(V3 a, V3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
double norm(V3 a) { return std::sqrt(dot(a, a)); }
V3 scale(V3 a, double s) { return {a.x * s, a.y * s, a.z * s}; }

}  // namespace

ImportResult import_garment(const char* obj, size_t n, const Npz& base, const ImportOptions& o) {
    ImportResult r;
    Mesh m = parse_obj(obj, n);
    size_t nv0 = m.v.size() / 3;

    // units: a garment is ~0.3-2 m across; larger extents mean cm or mm
    float lo[3] = {INFINITY, INFINITY, INFINITY}, hi[3] = {-INFINITY, -INFINITY, -INFINITY};
    for (size_t i = 0; i < nv0; ++i)
        for (int c = 0; c < 3; ++c) lo[c] = std::min(lo[c], m.v[i * 3 + c]), hi[c] = std::max(hi[c], m.v[i * 3 + c]);
    double extent = std::max({hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]});
    double s = o.scale > 0 ? o.scale : extent < 5 ? 1.0 : extent < 500 ? 0.01 : 0.001;
    r.scale = s;
    for (size_t i = 0; i < nv0; ++i)
        for (int c = 0; c < 3; ++c) m.v[i * 3 + c] = float(m.v[i * 3 + c] * s + o.offset[c]);

    // weld vertices closer than o.weld (metres) on a grid, drop unused vertices and degenerate triangles
    std::vector<int32_t> remap(nv0, -1);
    std::unordered_map<uint64_t, std::vector<int32_t>> cells;
    std::vector<float> pos;
    std::vector<char> used(nv0, 0);
    for (int32_t i : m.f) used[i] = 1;
    double w = o.weld > 0 ? o.weld : 1e-9;
    for (size_t i = 0; i < nv0; ++i) {
        if (!used[i]) continue;
        auto key = [&](int dx, int dy, int dz) {
            int64_t q[3];
            for (int c = 0; c < 3; ++c) q[c] = int64_t(std::floor(m.v[i * 3 + c] / w)) + (c == 0 ? dx : c == 1 ? dy : dz);
            return (uint64_t(q[0] & 0x1fffff) << 42) | (uint64_t(q[1] & 0x1fffff) << 21) | uint64_t(q[2] & 0x1fffff);
        };
        int32_t found = -1;
        for (int dx = -1; dx <= 1 && found < 0; ++dx)
            for (int dy = -1; dy <= 1 && found < 0; ++dy)
                for (int dz = -1; dz <= 1 && found < 0; ++dz) {
                    auto it = cells.find(key(dx, dy, dz));
                    if (it == cells.end() || o.weld <= 0) continue;
                    V3 b{m.v[i * 3], m.v[i * 3 + 1], m.v[i * 3 + 2]};
                    for (int32_t j : it->second)
                        if (found < 0 && norm(sub(V3{pos[j * 3], pos[j * 3 + 1], pos[j * 3 + 2]}, b)) <= o.weld) found = j;
                }
        if (found < 0) {
            found = int32_t(pos.size() / 3);
            pos.insert(pos.end(), {m.v[i * 3], m.v[i * 3 + 1], m.v[i * 3 + 2]});
            cells[key(0, 0, 0)].push_back(found);
        } else {
            r.welded++;
        }
        remap[i] = found;
    }
    int nv = int(pos.size() / 3);
    if (nv > o.max_vertices)
        throw std::runtime_error("garment has " + std::to_string(nv) + " vertices; the limit is " + std::to_string(o.max_vertices));
    auto P = [&](int32_t i) { return V3{pos[i * 3], pos[i * 3 + 1], pos[i * 3 + 2]}; };

    std::vector<int32_t> faces;
    for (size_t t = 0; t < m.f.size(); t += 3) {
        int32_t a = remap[m.f[t]], b = remap[m.f[t + 1]], c = remap[m.f[t + 2]];
        if (a == b || b == c || a == c || norm(cross(sub(P(b), P(a)), sub(P(c), P(a)))) <= 2e-12) {
            r.dropped_faces++;
            continue;
        }
        faces.insert(faces.end(), {a, b, c});
    }
    int nf = int(faces.size() / 3);
    if (!nf) throw std::runtime_error("garment has no valid triangles");
    // the weld can leave vertices without faces (all their faces degenerate): those stay as free points, which the
    // solver handles, but report them
    {
        std::vector<char> u(nv, 0);
        for (int32_t i : faces) u[i] = 1;
        for (char x : u) r.loose_vertices += !x;
    }

    // edges (sorted pairs, sorted like Python's sorted(dict)) and hinges (mesh_topology)
    std::map<std::pair<int32_t, int32_t>, std::vector<int32_t>> adj;
    for (int t = 0; t < nf; ++t)
        for (int k = 0; k < 3; ++k) {
            int32_t a = faces[t * 3 + k], b = faces[t * 3 + (k + 1) % 3];
            adj[{std::min(a, b), std::max(a, b)}].push_back(t);
        }
    std::vector<int32_t> edges, hinges;
    std::vector<float> bend_w;
    std::map<std::pair<int32_t, int32_t>, int32_t> edge_id;
    for (auto& [e, fs] : adj) {
        if (fs.size() > 2) r.nonmanifold_edges++;
        edge_id[e] = int32_t(edges.size() / 2);
        edges.insert(edges.end(), {e.first, e.second});
        if (fs.size() == 1) r.boundary_edges++;
    }
    if (r.nonmanifold_edges)
        throw std::runtime_error(std::to_string(r.nonmanifold_edges) + " edges belong to more than two triangles (non-manifold)");
    // hinge order: face-insertion order of the Python dict; the order only changes float summation order
    for (int t = 0; t < nf; ++t)
        for (int k = 0; k < 3; ++k) {
            int32_t a = faces[t * 3 + k], b = faces[t * 3 + (k + 1) % 3];
            auto& fs = adj[{std::min(a, b), std::max(a, b)}];
            if (fs.size() != 2 || fs[0] != t) continue;
            int32_t e0 = std::min(a, b), e1 = std::max(a, b), opp[2];
            for (int j = 0; j < 2; ++j)
                for (int q = 0; q < 3; ++q) {
                    int32_t x = faces[fs[j] * 3 + q];
                    if (x != e0 && x != e1) opp[j] = x;
                }
            hinges.insert(hinges.end(), {opp[0], opp[1], e0, e1});
            bend_w.push_back(float(o.edge_ke * norm(sub(P(e1), P(e0)))));
        }

    // per-face rest frame (ModelBuilder._build_geometry), areas, lumped masses
    std::vector<float> dm_inv(size_t(nf) * 4), area(nf), mass(nv, 0.f);
    for (int t = 0; t < nf; ++t) {
        V3 x0 = P(faces[t * 3]), first = sub(P(faces[t * 3 + 1]), x0), second = sub(P(faces[t * 3 + 2]), x0);
        V3 cr = cross(first, second);
        double A = 0.5 * norm(cr);
        V3 b0 = scale(first, 1 / norm(first));
        V3 nrm = scale(cr, 1 / norm(cr));
        V3 b1 = cross(nrm, b0);
        b1 = scale(b1, 1 / norm(b1));
        double d00 = dot(b0, first), d01 = dot(b0, second), d10 = dot(b1, first), d11 = dot(b1, second);
        double det = d00 * d11 - d01 * d10;
        dm_inv[t * 4 + 0] = float(d11 / det);
        dm_inv[t * 4 + 1] = float(-d01 / det);
        dm_inv[t * 4 + 2] = float(-d10 / det);
        dm_inv[t * 4 + 3] = float(d00 / det);
        area[t] = float(A);
        for (int k = 0; k < 3; ++k) mass[faces[t * 3 + k]] += float(A / 3 * o.density);
    }

    // contact filters, filter_rings = 1 (rumba): vertex-vs-incident-face and edge-vs-edge-sharing-a-vertex keys,
    // sorted. No pair beyond the mesh neighbourhood, so no offsets (as _filter_offsets returns None).
    // shortcut: filter_rings = 1 only; rings = 2 (other example configs) needs the 2-ring products of contact_filter_keys
    int64_t ne = int64_t(edges.size() / 2);
    std::vector<int64_t> vt, ee;
    std::vector<std::vector<int32_t>> v_edges(nv);
    for (int t = 0; t < nf; ++t)
        for (int k = 0; k < 3; ++k) vt.push_back(int64_t(faces[t * 3 + k]) * nf + t);
    for (int64_t e = 0; e < ne; ++e) v_edges[edges[e * 2]].push_back(int32_t(e)), v_edges[edges[e * 2 + 1]].push_back(int32_t(e));
    for (int64_t e = 0; e < ne; ++e)
        for (int c = 0; c < 2; ++c)
            for (int32_t g : v_edges[edges[e * 2 + c]])
                if (g != e) ee.push_back(e * ne + g);
    std::sort(vt.begin(), vt.end());
    vt.erase(std::unique(vt.begin(), vt.end()), vt.end());
    std::sort(ee.begin(), ee.end());
    ee.erase(std::unique(ee.begin(), ee.end()), ee.end());

    // network graph (MeshGraph.build over edges, reversed edges and self loops): neighbours grouped by destination
    std::vector<int32_t> row(nv + 1, 0), nbr;
    for (int64_t e = 0; e < ne; ++e) row[edges[e * 2 + 1] + 1]++, row[edges[e * 2] + 1]++;
    for (int i = 0; i < nv; ++i) row[i + 1]++;
    for (int i = 0; i < nv; ++i) row[i + 1] += row[i];
    nbr.resize(row[nv]);
    std::vector<int32_t> fill(row.begin(), row.end() - 1);
    for (int64_t e = 0; e < ne; ++e) nbr[fill[edges[e * 2 + 1]]++] = edges[e * 2];
    for (int64_t e = 0; e < ne; ++e) nbr[fill[edges[e * 2]]++] = edges[e * 2 + 1];
    for (int i = 0; i < nv; ++i) nbr[fill[i]++] = i;

    // initial overlap with the body at frame 0: cloth vertices behind the nearest body vertex's normal
    {
        const NpyArray& bf = base["body_frames"];
        int nbv = int(bf.shape[1]);
        const float* b = bf.as<float>();
        std::vector<int32_t> bfaces(base["body_faces"].count());
        const NpyArray& bfa = base["body_faces"];
        for (size_t i = 0; i < bfaces.size(); ++i) bfaces[i] = bfa.itemsize == 8 ? int32_t(bfa.as<int64_t>()[i]) : bfa.as<int32_t>()[i];
        std::vector<V3> bn(nbv, V3{0, 0, 0});
        for (size_t t = 0; t < bfaces.size(); t += 3) {
            auto B = [&](int32_t i) { return V3{b[i * 3], b[i * 3 + 1], b[i * 3 + 2]}; };
            V3 c = cross(sub(B(bfaces[t + 1]), B(bfaces[t])), sub(B(bfaces[t + 2]), B(bfaces[t])));
            for (int k = 0; k < 3; ++k) {
                V3& x = bn[bfaces[t + k]];
                x = {x.x + c.x, x.y + c.y, x.z + c.z};
            }
        }
        const double cell = 0.05;
        std::unordered_map<uint64_t, std::vector<int32_t>> grid;
        auto ck = [&](int64_t x, int64_t y, int64_t z) {
            return (uint64_t(x & 0x1fffff) << 42) | (uint64_t(y & 0x1fffff) << 21) | uint64_t(z & 0x1fffff);
        };
        for (int i = 0; i < nbv; ++i)
            grid[ck(int64_t(std::floor(b[i * 3] / cell)), int64_t(std::floor(b[i * 3 + 1] / cell)), int64_t(std::floor(b[i * 3 + 2] / cell)))].push_back(i);
        for (int i = 0; i < nv; ++i) {
            V3 p = P(i);
            int64_t q[3] = {int64_t(std::floor(p.x / cell)), int64_t(std::floor(p.y / cell)), int64_t(std::floor(p.z / cell))};
            double best = INFINITY;
            int32_t bi = -1;
            for (int dx = -1; dx <= 1; ++dx)
                for (int dy = -1; dy <= 1; ++dy)
                    for (int dz = -1; dz <= 1; ++dz) {
                        auto it = grid.find(ck(q[0] + dx, q[1] + dy, q[2] + dz));
                        if (it == grid.end()) continue;
                        for (int32_t j : it->second) {
                            double d = norm(sub(p, V3{b[j * 3], b[j * 3 + 1], b[j * 3 + 2]}));
                            if (d < best) best = d, bi = j;
                        }
                    }
            if (bi >= 0 && dot(sub(p, V3{b[bi * 3], b[bi * 3 + 1], b[bi * 3 + 2]}), bn[bi]) < 0) r.inside_body++;
        }
    }

    // the scene pack: body, motion and solver scalars from the base pack, cloth arrays from here
    auto pk = std::make_unique<Npz>();
    for (auto& [k, a] : base.arrays)
        if (k.rfind("body_", 0) == 0 || k == "scalars_json" || k == "save_stride") pk->arrays[k] = a;
    std::vector<float> zeros(size_t(nv) * 3, 0.f);
    std::vector<int32_t> ident(nv);
    for (int i = 0; i < nv; ++i) ident[i] = i;
    pk->put("positions", "<f4", {nv, 3}, pos);
    pk->put("velocity", "<f4", {nv, 3}, zeros);
    pk->put("faces", "<i4", {nf, 3}, faces);
    pk->put("orig_faces", "<i4", {nf, 3}, faces);
    pk->put("inv_perm", "<i4", {nv}, ident);  // shortcut: no Morton reorder (slower cache use on big meshes)
    pk->put("edges", "<i4", {ne, 2}, edges);
    pk->put("bending_indices", "<i4", {int64_t(hinges.size() / 4), 4}, hinges);
    pk->put("bending_weight", "<f4", {int64_t(bend_w.size())}, bend_w);
    pk->put("vertex_mass", "<f4", {nv}, mass);
    pk->put("dm_inverse", "<f4", {nf, 2, 2}, dm_inv);
    pk->put("face_area", "<f4", {nf}, area);
    pk->put("pinned", "|u1", {nv}, std::vector<uint8_t>(nv, 0));
    pk->put("vt_filter", "<i8", {int64_t(vt.size())}, vt);
    pk->put("ee_filter", "<i8", {int64_t(ee.size())}, ee);
    pk->put("vt_filter_offsets", "<i4", {0}, std::vector<int32_t>());
    pk->put("ee_filter_offsets", "<i4", {0}, std::vector<int32_t>());
    pk->put("graph_neighbors", "<i4", {int64_t(nbr.size())}, nbr);
    pk->put("graph_row_ptr", "<i4", {nv + 1}, row);
    pk->put("stitch_indices", "<i8", {0, 3}, std::vector<int64_t>());
    pk->put("stitch_ratios", "<f4", {0}, std::vector<float>());
    r.pack = std::move(pk);
    r.vertices = nv;
    r.faces = nf;
    r.input_vertices = int(nv0);
    return r;
}

std::string ImportResult::json() const {
    char b[512];
    snprintf(b, sizeof b,
             "{\"vertices\":%d,\"faces\":%d,\"inputVertices\":%d,\"scale\":%g,\"welded\":%d,\"droppedFaces\":%d,"
             "\"looseVertices\":%d,\"boundaryEdges\":%d,\"insideBody\":%d}",
             vertices, faces, input_vertices, scale, welded, dropped_faces, loose_vertices, boundary_edges, inside_body);
    return b;
}
