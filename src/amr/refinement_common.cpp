#include "refinement_common.h"

#include <algorithm>
#include <bit>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>

namespace amr_detail {

namespace {

using Vec3 = std::array<double, 3>;

Vec3 sub(const Vec3& a, const Vec3& b) { return {a[0] - b[0], a[1] - b[1], a[2] - b[2]}; }
Vec3 cross(const Vec3& a, const Vec3& b) {
    return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}
double dot(const Vec3& a, const Vec3& b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }

using Key = std::array<uint32_t, 3>;
Key sorted(Key key) {
    std::sort(key.begin(), key.end());
    return key;
}
Key face_nodes(const std::array<uint32_t, 4>& n, int opposite) {
    Key face{};
    for (int j = 0, f = 0; j < 4; ++j)
        if (j != opposite) face[f++] = n[j];
    return face;
}

} // namespace

template<class Tet>
VertexIncidence::VertexIncidence(std::size_t nodes, std::span<const Tet> elements)
    : offsets_(nodes + 1), tets_(4 * elements.size()) {
    for (const auto& tet : elements)
        for (auto node : tet.node) ++offsets_[node + 1];
    std::partial_sum(offsets_.begin(), offsets_.end(), offsets_.begin());
    auto cursor = offsets_;
    for (uint32_t k = 0; k < elements.size(); ++k)
        for (auto node : elements[k].node) tets_[cursor[node]++] = k;
}

VertexIncidence::VertexIncidence(const MeshProperties& mesh)
    : VertexIncidence(mesh.nodes.size(), std::span(mesh.elements)) {}

VertexIncidence::VertexIncidence(std::span<const WorkTet> tets, std::size_t nodes)
    : VertexIncidence(nodes, tets) {}

WorkMesh::WorkMesh(const MeshProperties& input_mesh, uint64_t max_new_nodes, std::string who)
    : input(input_mesh), nodes(input_mesh.nodes), max_new_nodes_(max_new_nodes), who_(std::move(who)) {
    node_parents.reserve(nodes.size());
    for (uint32_t i = 0; i < nodes.size(); ++i) node_parents.push_back({i, i});
}

std::optional<uint32_t> WorkMesh::find_midpoint(uint32_t a, uint32_t b) const {
    const auto found = midpoints_.find(edge_key(a, b));
    if (found == midpoints_.end()) return std::nullopt;
    return found->second;
}

uint32_t WorkMesh::midpoint(uint32_t a, uint32_t b) {
    const auto [it, inserted] = midpoints_.try_emplace(edge_key(a, b), 0);
    if (!inserted) return it->second;
    if (new_nodes() >= max_new_nodes_) {
        midpoints_.erase(it);
        throw std::runtime_error(who_ + ": more than " + std::to_string(max_new_nodes_) +
                                 " new nodes (Settings::max_new_nodes)");
    }
    if (a > b) std::swap(a, b);
    const Vec3 &p = nodes[a], &q = nodes[b];
    nodes.push_back({0.5 * (p[0] + q[0]), 0.5 * (p[1] + q[1]), 0.5 * (p[2] + q[2])});
    node_parents.push_back({a, b});
    it->second = static_cast<uint32_t>(nodes.size() - 1);
    return it->second;
}

double WorkMesh::length2(uint32_t a, uint32_t b) const {
    if (a > b) std::swap(a, b);
    const Vec3 d = sub(nodes[b], nodes[a]);
    return dot(d, d);
}

double volume6(const std::vector<std::array<double, 3>>& nodes, const std::array<uint32_t, 4>& n) {
    const Vec3& p0 = nodes[n[0]];
    return dot(sub(nodes[n[1]], p0), cross(sub(nodes[n[2]], p0), sub(nodes[n[3]], p0)));
}

void WorkMesh::subdivide(const WorkTet& t, std::span<const ChildTemplate> children, std::vector<WorkTet>& out) {
    for (const ChildTemplate& tmpl : children) {
        WorkTet child;
        child.material = t.material;
        std::array<unsigned, 4> mask{};
        for (int q = 0; q < 4; ++q) {
            const LocalPoint p = tmpl[q];
            child.node[q] = p.a == p.b ? t.node[p.a] : midpoint(t.node[p.a], t.node[p.b]);
            mask[q] = (1u << p.a) | (1u << p.b);
        }
        // A child face lies in a face of t when its points use only three of t's nodes.
        for (int q = 0; q < 4; ++q) {
            unsigned used = 0;
            for (int r = 0; r < 4; ++r)
                if (r != q) used |= mask[r];
            const bool in_face = std::popcount(used) == 3;
            const int face = std::countr_zero(~used & 0xFu);
            child.face_tag[q] = in_face ? t.face_tag[face] : no_tag;
            child.surface_tag[q] = in_face ? t.surface_tag[face] : no_tag;
        }
        const double v = volume6(nodes, child.node);
        if (v == 0) throw std::logic_error(who_ + ": made a tet of zero volume");
        if (v < 0) {
            std::swap(child.node[2], child.node[3]);
            std::swap(child.face_tag[2], child.face_tag[3]);
            std::swap(child.surface_tag[2], child.surface_tag[3]);
        }
        child.ancestor = t.ancestor;
        out.push_back(child);
    }
}

namespace {

// (sorted nodes, index) of every triangle, sorted, for find_face.
template <class Triangle>
std::vector<std::pair<Key, int32_t>> face_index(const std::vector<Triangle>& triangles,
                                               std::vector<char>& tagged_node) {
    std::vector<std::pair<Key, int32_t>> index;
    index.reserve(triangles.size());
    for (std::size_t b = 0; b < triangles.size(); ++b) {
        for (auto node : triangles[b].node) tagged_node[node] = 1;
        index.emplace_back(sorted(triangles[b].node), static_cast<int32_t>(b));
    }
    std::sort(index.begin(), index.end());
    return index;
}

int32_t find_face(const std::vector<std::pair<Key, int32_t>>& index, const Key& key) {
    const auto found = std::lower_bound(index.begin(), index.end(), std::make_pair(key, int32_t{-1}));
    return found != index.end() && found->first == key ? found->second : no_tag;
}

// The triangle's nodes turned to the orientation of `original` (a triangle of the input mesh
// it lies in).
Key orient_like(const MeshProperties& input, const Key& original, const std::vector<Vec3>& nodes, Key face) {
    const Vec3 n_in = cross(sub(input.nodes[original[1]], input.nodes[original[0]]),
                            sub(input.nodes[original[2]], input.nodes[original[0]]));
    const Vec3 n_out = cross(sub(nodes[face[1]], nodes[face[0]]), sub(nodes[face[2]], nodes[face[0]]));
    if (dot(n_in, n_out) < 0) std::swap(face[1], face[2]);
    return face;
}

} // namespace

std::vector<WorkTet> initial_tets(const MeshProperties& input) {
    std::vector<char> tagged_node(input.nodes.size());
    const auto boundary = face_index(input.boundary_elements, tagged_node);
    const auto surfaces = face_index(input.tagged_faces, tagged_node);

    std::vector<WorkTet> tets(input.elements.size());
    for (uint32_t k = 0; k < input.elements.size(); ++k) {
        WorkTet& t = tets[k];
        t.node = input.elements[k].node;
        t.material = input.elements[k].material;
        t.ancestor = k;
        t.face_tag.fill(no_tag);
        t.surface_tag.fill(no_tag);
        for (int i = 0; i < 4; ++i) {
            const auto face = face_nodes(t.node, i);
            if (!tagged_node[face[0]] || !tagged_node[face[1]] || !tagged_node[face[2]]) continue;
            const Key key = sorted(face);
            t.face_tag[i] = find_face(boundary, key);
            t.surface_tag[i] = find_face(surfaces, key);
        }
    }
    return tets;
}

RefinementResult output(WorkMesh& work, const std::vector<WorkTet>& tets) {
    const MeshProperties& input = work.input;
    RefinementResult result;
    MeshProperties& mesh = result.mesh;
    mesh.nodes = std::move(work.nodes);
    mesh.elements.reserve(tets.size());
    result.parents.elements.reserve(tets.size());

    struct Tagged {
        Key key;
        Key nodes;
        int32_t tag;
    };
    std::vector<Tagged> tagged, surfaces;
    for (const WorkTet& t : tets) {
        mesh.elements.push_back({t.node, t.material});
        result.parents.elements.push_back(t.ancestor);
        for (int i = 0; i < 4; ++i) {
            if (t.face_tag[i] == no_tag && t.surface_tag[i] == no_tag) continue;
            const Key nodes = face_nodes(t.node, i);
            if (t.face_tag[i] != no_tag) tagged.push_back({sorted(nodes), nodes, t.face_tag[i]});
            if (t.surface_tag[i] != no_tag) surfaces.push_back({sorted(nodes), nodes, t.surface_tag[i]});
        }
    }
    // A tagged interior face is seen from both sides; keep it once.
    const auto unique_faces = [](std::vector<Tagged>& faces) {
        std::sort(faces.begin(), faces.end(), [](const Tagged& a, const Tagged& b) { return a.key < b.key; });
        faces.erase(std::unique(faces.begin(), faces.end(), [](const Tagged& a, const Tagged& b) { return a.key == b.key; }),
                    faces.end());
    };
    unique_faces(tagged);
    unique_faces(surfaces);
    // Each keeps the orientation of the input triangle it lies in.
    mesh.boundary_elements.reserve(tagged.size());
    for (const Tagged& f : tagged) {
        const auto& original = input.boundary_elements[f.tag];
        mesh.boundary_elements.push_back({orient_like(input, original.node, mesh.nodes, f.nodes), original.boundary_condition});
    }
    mesh.tagged_faces.reserve(surfaces.size());
    for (const Tagged& f : surfaces) {
        const auto& original = input.tagged_faces[f.tag];
        mesh.tagged_faces.push_back({orient_like(input, original.node, mesh.nodes, f.nodes), original.tag});
    }

    mesh.boundary_conditions = input.boundary_conditions;
    mesh.materials = input.materials;
    mesh.charges = input.charges;
    mesh.screened = input.screened;
    build_neighbours(mesh);
    result.parents.nodes = std::move(work.node_parents);
    return result;
}

void build_neighbours(MeshProperties& mesh) {
    struct TetFace {
        std::array<uint32_t, 2> key;
        uint64_t face;  // 4 * element + local face
    };
    // Bucket by the smallest node ID so each sort uses only the other two IDs.
    std::vector<std::size_t> offsets(mesh.nodes.size() + 1);
    for (const auto& tet : mesh.elements) {
        const auto min = std::ranges::min_element(tet.node);
        const auto face = face_nodes(tet.node, static_cast<int>(min - tet.node.begin()));
        offsets[*min + 1] += 3;
        ++offsets[*std::ranges::min_element(face) + 1];
    }
    std::partial_sum(offsets.begin(), offsets.end(), offsets.begin());
    auto cursor = offsets;
    std::vector<TetFace> all(offsets.back());
    for (uint32_t k = 0; k < mesh.elements.size(); ++k) {
        for (uint8_t i = 0; i < 4; ++i) {
            const auto key = sorted(face_nodes(mesh.elements[k].node, i));
            all[cursor[key[0]]++] = {{key[1], key[2]}, 4 * uint64_t{k} + i};
        }
    }
    mesh.neighbours.assign(mesh.elements.size(), MeshProperties::no_neighbours);
    for (std::size_t node = 0; node < mesh.nodes.size(); ++node) {
        auto faces = std::span<TetFace>(all).subspan(offsets[node], offsets[node + 1] - offsets[node]);
        std::ranges::sort(faces, {}, &TetFace::key);
        for (std::size_t i = 1; i < faces.size(); ++i) {
            if (faces[i].key != faces[i - 1].key) continue;
            const auto a = faces[i - 1].face, b = faces[i].face;
            mesh.neighbours[a / 4][a % 4] = static_cast<uint32_t>(b / 4);
            mesh.neighbours[b / 4][b % 4] = static_cast<uint32_t>(a / 4);
        }
    }
}

} // namespace amr_detail
