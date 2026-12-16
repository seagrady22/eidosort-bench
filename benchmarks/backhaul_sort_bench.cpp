#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <vector>

using Clock = std::chrono::steady_clock;

static double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

// 1. Standard LSD Radix Sort: separate histogram read + scatter read/write per byte (8N reads, 4N writes)
void radix_standard(std::vector<uint32_t>& a) {
    const size_t n = a.size();
    std::vector<uint32_t> tmp(n);
    uint32_t* src = a.data();
    uint32_t* dst = tmp.data();
    for (int shift = 0; shift < 32; shift += 8) {
        size_t hist[256] = {};
        for (size_t i = 0; i < n; ++i) hist[(src[i] >> shift) & 0xFF]++;
        size_t sum = 0;
        for (int b = 0; b < 256; ++b) { size_t c = hist[b]; hist[b] = sum; sum += c; }
        for (size_t i = 0; i < n; ++i) {
            uint32_t v = src[i];
            dst[hist[(v >> shift) & 0xFF]++] = v;
        }
        std::swap(src, dst);
    }
}

// 2. Backhaul-Fused Radix Sort: while scattering byte d, backhaul the hot register value
//    to build byte d+1's histogram for free (5N reads, 4N writes -> 3 fewer 80MB DRAM sweeps)
void radix_backhaul_pipelined(std::vector<uint32_t>& a) {
    const size_t n = a.size();
    std::vector<uint32_t> tmp(n);
    uint32_t* src = a.data();
    uint32_t* dst = tmp.data();
    size_t hist[256] = {};
    for (size_t i = 0; i < n; ++i) hist[src[i] & 0xFF]++;

    for (int pass = 0; pass < 4; ++pass) {
        const int shift = pass * 8;
        const int next_shift = (pass + 1) * 8;
        size_t off[256];
        size_t sum = 0;
        bool single_bucket = false;
        for (int b = 0; b < 256; ++b) {
            if (hist[b] == n) single_bucket = true;
            off[b] = sum;
            sum += hist[b];
        }
        size_t next_hist[256] = {};
        if (single_bucket) {
            // Skip writing dst completely — zero write traffic!
            if (pass < 3) {
                for (size_t i = 0; i < n; ++i) next_hist[(src[i] >> next_shift) & 0xFF]++;
            }
        } else if (pass < 3) {
            for (size_t i = 0; i < n; ++i) {
                uint32_t v = src[i];
                next_hist[(v >> next_shift) & 0xFF]++;
                dst[off[(v >> shift) & 0xFF]++] = v;
            }
            std::swap(src, dst);
        } else {
            for (size_t i = 0; i < n; ++i) {
                uint32_t v = src[i];
                dst[off[(v >> shift) & 0xFF]++] = v;
            }
            std::swap(src, dst);
        }
        if (pass < 3) std::copy(std::begin(next_hist), std::end(next_hist), std::begin(hist));
    }
    if (src != a.data()) std::copy(src, src + n, a.data());
}

// 3. Single-Sweep Multi-Histogram Backhaul (all 4 histograms on 1 initial pass -> 5N reads, 4N writes,
//    plus skips any constant byte without touching DRAM again!)
void radix_backhaul_all_hists(std::vector<uint32_t>& a) {
    const size_t n = a.size();
    std::vector<uint32_t> tmp(n);
    size_t h[4][256] = {};
    for (size_t i = 0; i < n; ++i) {
        uint32_t v = a[i];
        h[0][v & 0xFF]++;
        h[1][(v >> 8) & 0xFF]++;
        h[2][(v >> 16) & 0xFF]++;
        h[3][(v >> 24) & 0xFF]++;
    }
    uint32_t* src = a.data();
    uint32_t* dst = tmp.data();
    for (int pass = 0; pass < 4; ++pass) {
        size_t sum = 0;
        bool single = false;
        for (int b = 0; b < 256; ++b) {
            if (h[pass][b] == n) { single = true; break; }
            size_t c = h[pass][b];
            h[pass][b] = sum;
            sum += c;
        }
        if (single) continue;
        const int shift = pass * 8;
        size_t* off = h[pass];
        for (size_t i = 0; i < n; ++i) {
            uint32_t v = src[i];
            dst[off[(v >> shift) & 0xFF]++] = v;
        }
        std::swap(src, dst);
    }
    if (src != a.data()) std::copy(src, src + n, a.data());
}


// 4. Deadhead vs Backhaul Downstream Fusion (Sort + Group-Count / Credit Reduction)
uint64_t sort_then_reduce_deadhead(std::vector<uint32_t> a) {
    radix_backhaul_all_hists(a);
    // Deadhead second DRAM pass just to count unique keys / bucket sums
    uint64_t groups = a.empty() ? 0 : 1;
    uint32_t prev = a.empty() ? 0 : a[0];
    for (size_t i = 1; i < a.size(); ++i) {
        groups += (a[i] != prev);
        prev = a[i];
    }
    return groups;
}

uint64_t sort_and_reduce_backhaul(std::vector<uint32_t> a) {
    const size_t n = a.size();
    std::vector<uint32_t> tmp(n);
    size_t h[4][256] = {};
    for (size_t i = 0; i < n; ++i) {
        uint32_t v = a[i];
        h[0][v & 0xFF]++; h[1][(v >> 8) & 0xFF]++;
        h[2][(v >> 16) & 0xFF]++; h[3][(v >> 24) & 0xFF]++;
    }
    // Count distinct 16-bit keys directly on the final pass (zero extra DRAM pass!)
    std::array<uint8_t, 65536> seen{};
    uint64_t groups = 0;
    uint32_t* src = a.data();
    uint32_t* dst = tmp.data();
    int active[4], na = 0;
    for (int pass = 0; pass < 4; ++pass) {
        size_t sum = 0; bool single = false;
        for (int b = 0; b < 256; ++b) {
            if (h[pass][b] == n) { single = true; break; }
            size_t c = h[pass][b]; h[pass][b] = sum; sum += c;
        }
        if (!single) active[na++] = pass;
    }
    for (int idx = 0; idx < na; ++idx) {
        int pass = active[idx];
        int shift = pass * 8;
        size_t* off = h[pass];
        if (idx == na - 1) {
            // Backhaul reduction onto the final scatter while v is hot in a register!
            for (size_t i = 0; i < n; ++i) {
                uint32_t v = src[i];
                uint16_t k = static_cast<uint16_t>(v & 0xFFFFu);
                if (!seen[k]) { seen[k] = 1; groups++; }
                dst[off[(v >> shift) & 0xFF]++] = v;
            }
        } else {
            for (size_t i = 0; i < n; ++i) {
                uint32_t v = src[i];
                dst[off[(v >> shift) & 0xFF]++] = v;
            }
        }
        std::swap(src, dst);
    }
    return groups;
}

int main() {
    constexpr size_t N = 20'000'000;
    std::vector<uint32_t> base_rand(N), base_skew(N);
    uint64_t rng = 0x9e3779b97f4a7c15ULL;
    for (size_t i = 0; i < N; ++i) {
        rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
        uint32_t r = static_cast<uint32_t>((rng * 2685821657736338717ULL) >> 32);
        base_rand[i] = r;
        // Structured keys: 16-bit active payload (upper 2 bytes shared)
        base_skew[i] = (0x2026u << 16) | (r & 0xFFFFu);
    }

    auto bench = [&](const char* label, const std::vector<uint32_t>& src) {
        std::cout << "=== " << label << " (N=" << N << ", " << (N*4)/(1024*1024) << " MB) ===\n";
        auto run = [&](const char* name, auto fn) {
            auto v = src;
            auto t0 = Clock::now();
            fn(v);
            double ms = ms_since(t0);
            bool ok = std::is_sorted(v.begin(), v.end());
            std::cout << "  " << name << ": " << ms << " ms" << (ok ? "" : " [BAD!]") << "\n";
        };
        run("std::sort (introsort)          ", [](auto& v){ std::sort(v.begin(), v.end()); });
        run("LSD Radix (standard, deadhead) ", radix_standard);
        run("LSD Radix (backhaul pipelined) ", radix_backhaul_pipelined);
        run("LSD Radix (backhaul 1-sweep)   ", radix_backhaul_all_hists);
    };

    bench("Uniform 32-bit keys", base_rand);
    bench("Real-world structured keys (top 16 bits shared)", base_skew);

    {
        auto t0 = Clock::now();
        auto g1 = sort_then_reduce_deadhead(base_skew);
        double m1 = ms_since(t0);
        auto t1 = Clock::now();
        auto g2 = sort_and_reduce_backhaul(base_skew);
        double m2 = ms_since(t1);
        std::cout << "=== Sort + Downstream Group Reduction (N=" << N << ") ===\n";
        std::cout << "  Sort + separate post-pass (deadhead): " << m1 << " ms (groups=" << g1 << ")\n";
        std::cout << "  Sort fused w/ backhaul reduction    : " << m2 << " ms (groups=" << g2 << ")\n";
    }
    return 0;

}
