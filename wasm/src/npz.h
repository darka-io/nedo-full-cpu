// Minimal reader for uncompressed .npz files (numpy.savez): stored zip entries holding .npy arrays.
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

struct NpyArray {
    std::string descr;  // e.g. "<f4", "<i4", "<i8", "|u1", "<f8"
    std::vector<int64_t> shape;
    const uint8_t* data = nullptr;
    size_t itemsize = 0;
    size_t count() const { size_t n = 1; for (auto s : shape) n *= size_t(s); return n; }
    size_t nbytes() const { return count() * itemsize; }
    char kind() const { return descr[1]; }  // 'f', 'i', 'u', 'b'
    template <class T> const T* as() const {
        if (sizeof(T) != itemsize) throw std::runtime_error("npy itemsize mismatch for " + descr);
        return reinterpret_cast<const T*>(data);
    }
};

struct Npz {
    std::vector<uint8_t> bytes;
    std::map<std::string, NpyArray> arrays;

    explicit Npz(const std::string& path) {
        FILE* f = fopen(path.c_str(), "rb");
        if (!f) throw std::runtime_error("cannot open " + path);
        fseek(f, 0, SEEK_END);
        bytes.resize(size_t(ftell(f)));
        fseek(f, 0, SEEK_SET);
        if (fread(bytes.data(), 1, bytes.size(), f) != bytes.size()) throw std::runtime_error("short read " + path);
        fclose(f);
        parse();
    }
    // From memory: an uncompressed .npz (scene pack), or an NDW1 weights file (tools/ref_trace.py --mode weights):
    //   "NDW1" | uint32 LE header length H | H bytes JSON {"tensors":[{"name","shape","offset"}...]} | float32 data
    // NDW1 tensors are exposed as "net.<name>", like the scene.npz of the test harness.
    explicit Npz(std::vector<uint8_t>&& data) : bytes(std::move(data)) {
        if (bytes.size() >= 8 && memcmp(bytes.data(), "NDW1", 4) == 0)
            parse_weights();
        else
            parse();
    }
    Npz() = default;
    // an in-memory array owned by this Npz (scene import); also replaces an entry that points into another file
    template <class T> void put(const std::string& k, const char* descr, std::vector<int64_t> shape, std::vector<T> v) {
        owned.emplace_back(reinterpret_cast<const uint8_t*>(v.data()), reinterpret_cast<const uint8_t*>(v.data() + v.size()));
        NpyArray a;
        a.descr = descr;
        a.itemsize = sizeof(T);
        a.shape = std::move(shape);
        a.data = owned.back().data();
        arrays[k] = a;
    }
    std::vector<std::vector<uint8_t>> owned;
    bool has(const std::string& k) const { return arrays.count(k) != 0; }
    const NpyArray& operator[](const std::string& k) const {
        auto it = arrays.find(k);
        if (it == arrays.end()) throw std::runtime_error("npz: missing " + k);
        return it->second;
    }

private:
    void parse_weights() {
        size_t hlen = u32(4), base = 8 + hlen;
        if (base > bytes.size()) throw std::runtime_error("weights: truncated header");
        std::string h(reinterpret_cast<const char*>(&bytes[8]), hlen);
        for (size_t p = h.find("\"name\""); p != std::string::npos; p = h.find("\"name\"", p + 1)) {
            size_t q1 = h.find('"', h.find(':', p) + 1), q2 = h.find('"', q1 + 1);
            NpyArray a;
            a.descr = "<f4";
            a.itemsize = 4;
            size_t s = h.find('[', h.find("\"shape\"", q2)), t = h.find(']', s);
            for (size_t i = s + 1; i < t;) {
                size_t j = h.find_first_of(",]", i);
                std::string num = h.substr(i, j - i);
                if (num.find_first_not_of(" ") != std::string::npos) a.shape.push_back(std::stoll(num));
                i = j + 1;
            }
            size_t o = std::stoull(h.substr(h.find(':', h.find("\"offset\"", t)) + 1));
            a.data = &bytes[base + o];
            if (base + o + a.nbytes() > bytes.size()) throw std::runtime_error("weights: tensor past end");
            arrays["net." + h.substr(q1 + 1, q2 - q1 - 1)] = a;
        }
    }

    uint32_t u32(size_t o) const { uint32_t v; memcpy(&v, &bytes[o], 4); return v; }
    uint16_t u16(size_t o) const { uint16_t v; memcpy(&v, &bytes[o], 2); return v; }
    uint64_t u64(size_t o) const { uint64_t v; memcpy(&v, &bytes[o], 8); return v; }

    void parse() {
        if (bytes.size() < 22) throw std::runtime_error("npz: too small");
        size_t eocd = bytes.size() - 22;
        while (u32(eocd) != 0x06054b50) {
            if (eocd == 0 || bytes.size() - eocd > 65557) throw std::runtime_error("npz: no end of central directory");
            --eocd;
        }
        size_t entries = u16(eocd + 10);
        size_t cd = u32(eocd + 16);
        for (size_t e = 0; e < entries; ++e) {
            if (u32(cd) != 0x02014b50) throw std::runtime_error("npz: bad central directory");
            if (u16(cd + 10) != 0) throw std::runtime_error("npz: compressed entry (use numpy.savez)");
            size_t n = u16(cd + 28), x = u16(cd + 30), c = u16(cd + 32);
            uint64_t local = u32(cd + 42);
            std::string name(reinterpret_cast<const char*>(&bytes[cd + 46]), n);
            if (local == 0xFFFFFFFFu) {  // zip64 extra: sizes (if 0xFFFFFFFF) come first, then the offset
                size_t p = cd + 46 + n, end = p + x;
                while (p < end) {
                    uint16_t id = u16(p), len = u16(p + 2);
                    if (id == 1) {
                        size_t q = p + 4;
                        if (u32(cd + 24) == 0xFFFFFFFFu) q += 8;
                        if (u32(cd + 20) == 0xFFFFFFFFu) q += 8;
                        local = u64(q);
                    }
                    p += 4 + len;
                }
            }
            size_t data = local + 30 + u16(local + 26) + u16(local + 28);
            if (name.size() > 4 && name.compare(name.size() - 4, 4, ".npy") == 0) name.resize(name.size() - 4);
            arrays[name] = parse_npy(data);
            cd += 46 + n + x + c;
        }
    }

    NpyArray parse_npy(size_t o) const {
        if (memcmp(&bytes[o], "\x93NUMPY", 6) != 0) throw std::runtime_error("npz: bad npy magic");
        int major = bytes[o + 6];
        size_t hlen = major == 1 ? u16(o + 8) : u32(o + 8);
        size_t hstart = o + (major == 1 ? 10 : 12);
        std::string h(reinterpret_cast<const char*>(&bytes[hstart]), hlen);
        NpyArray a;
        size_t d = h.find("'descr'");
        size_t q1 = h.find('\'', h.find(':', d)), q2 = h.find('\'', q1 + 1);
        a.descr = h.substr(q1 + 1, q2 - q1 - 1);
        if (h.find("'fortran_order': True") != std::string::npos) throw std::runtime_error("npz: fortran order");
        a.itemsize = size_t(std::stoi(a.descr.substr(2)));
        size_t s = h.find('(', h.find("'shape'")), t = h.find(')', s);
        std::string dims = h.substr(s + 1, t - s - 1);
        size_t p = 0;
        while (p < dims.size()) {
            while (p < dims.size() && (dims[p] == ' ' || dims[p] == ',')) ++p;
            if (p >= dims.size()) break;
            size_t q = p;
            while (q < dims.size() && dims[q] != ',') ++q;
            a.shape.push_back(std::stoll(dims.substr(p, q - p)));
            p = q;
        }
        a.data = &bytes[hstart + hlen];
        return a;
    }
};
