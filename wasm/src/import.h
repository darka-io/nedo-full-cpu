// Garment import into an in-memory scene pack (src/import.cpp, IMPORTER.md).
#pragma once
#include <memory>
#include <string>

#include "npz.h"

struct ImportOptions {
    double scale = 0;               // 0: guess the units from the size (m, cm or mm)
    double offset[3] = {0, 0, 0};   // metres, added after scaling
    double weld = 1e-5;             // metres; 0 keeps every vertex
    int max_vertices = 40000;
    double density = 0.15;          // kg/m^2 (rumba material)
    double edge_ke = 4e-6;          // bending stiffness (rumba material)
};

struct ImportResult {
    std::unique_ptr<Npz> pack;
    int vertices = 0, faces = 0, input_vertices = 0, welded = 0, dropped_faces = 0, loose_vertices = 0;
    int boundary_edges = 0, nonmanifold_edges = 0, inside_body = 0;
    double scale = 1;
    std::string json() const;
};

// base: a loaded scene pack; its body, motion and solver scalars are reused. Throws std::runtime_error on bad input.
ImportResult import_garment(const char* obj, size_t n, const Npz& base, const ImportOptions& o);
