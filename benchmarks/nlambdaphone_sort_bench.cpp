// N-Eidophone / N-Lambdaphone Operator-Substitution Matrix Benchmark (C++20 -O2, M1 Max)
// Fair, skeptic-hardened benchmark:
//   - Equal 5 repetitions (reporting MEDIAN ms) for EVERY method including std::sort & std::stable_sort!
//   - Compares against BOTH Radix8 (8-pass 8-bit) AND Radix11 (6-pass 11-bit) + std::sort + std::stable_sort!
//   - Includes adversarial_trap (sorted 512-prefix + uniform random tail) to verify lossless fallback!
//   - Generalized Active-Bit Cluster Planner decomposes any sparse `diff_or` mask into minimal <=11-bit passes.
//   - Bit-exact verification (`a == ref`) on every dataset and every method.

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

static inline double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

static inline double us_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::micro>(Clock::now() - t0).count();
}

static double median_of(std::vector<double> vals) {
    std::sort(vals.begin(), vals.end());
    return vals[vals.size() / 2];
}

// ---------------------------------------------------------------------------
// Baseline 1: Full 8-pass 8-bit LSD Radix Sort (64-bit unsigned)
// ---------------------------------------------------------------------------
void radix8_full_u64(std::vector<uint64_t>& a, std::vector<uint64_t>& tmp) {
    const size_t n = a.size();
    if (n <= 1) return;
    tmp.resize(n);
    uint64_t* src = a.data();
    uint64_t* dst = tmp.data();
    for (int pass = 0; pass < 8; ++pass) {
        const int shift = pass * 8;
        size_t cnt[256] = {};
        for (size_t i = 0; i < n; ++i) ++cnt[(src[i] >> shift) & 0xFFu];
        size_t pref = 0;
        for (int b = 0; b < 256; ++b) {
            size_t c = cnt[b];
            cnt[b] = pref;
            pref += c;
        }
        for (size_t i = 0; i < n; ++i) {
            uint8_t byte = static_cast<uint8_t>((src[i] >> shift) & 0xFFu);
            dst[cnt[byte]++] = src[i];
        }
        std::swap(src, dst);
    }
    if (src != a.data()) std::memcpy(a.data(), src, n * sizeof(uint64_t));
}

// ---------------------------------------------------------------------------
// Baseline 2: Full 6-pass 11-bit LSD Radix Sort (11+11+11+11+10+10 = 64 bits)
// ---------------------------------------------------------------------------
void radix11_full_u64(std::vector<uint64_t>& a, std::vector<uint64_t>& tmp) {
    const size_t n = a.size();
    if (n <= 1) return;
    tmp.resize(n);
    uint64_t* src = a.data();
    uint64_t* dst = tmp.data();
    constexpr int widths[6] = {11, 11, 11, 11, 10, 10};
    int shift = 0;
    for (int pass = 0; pass < 6; ++pass) {
        const int w = widths[pass];
        const size_t buckets = size_t(1) << w;
        const uint64_t mask = (1ULL << w) - 1ULL;
        size_t cnt[2048] = {};
        for (size_t i = 0; i < n; ++i) ++cnt[(src[i] >> shift) & mask];
        size_t pref = 0;
        for (size_t b = 0; b < buckets; ++b) {
            size_t c = cnt[b];
            cnt[b] = pref;
            pref += c;
        }
        for (size_t i = 0; i < n; ++i) {
            size_t k = static_cast<size_t>((src[i] >> shift) & mask);
            dst[cnt[k]++] = src[i];
        }
        std::swap(src, dst);
        shift += w;
    }
    if (src != a.data()) std::memcpy(a.data(), src, n * sizeof(uint64_t));
}

// ---------------------------------------------------------------------------
// Operator-Driven Kernels selected by N-Lambdaphones
// ---------------------------------------------------------------------------

// Generalized Active-Bit Cluster Radix (Information / Bit-Entropy Lambdaphone):
// 1. Scans full array (`diff_or`) so missed sample outliers NEVER corrupt output.
// 2. Greedily covers every set bit of `diff_or` with minimal <=11-bit windows (skipping all
//    constant bit gaps!). On 36-bit split lat/lon (`0..17` + `32..49`), plans 4 passes (9+9+9+9)
//    instead of 6 Radix11 passes or 8 Radix8 passes!
void radix_active_clusters_u64(std::vector<uint64_t>& a, std::vector<uint64_t>& tmp) {
    const size_t n = a.size();
    if (n <= 1) return;
    uint64_t ref = a[0];
    uint64_t diff_or = 0;
    for (size_t i = 1; i < n; ++i) diff_or |= (a[i] ^ ref);
    if (diff_or == 0) return;

    struct Pass { int shift; int width; };
    std::array<Pass, 8> passes{};
    int n_passes = 0;
    uint64_t rem = diff_or;
    while (rem != 0) {
        int lo = std::countr_zero(rem);
        // Find highest active bit within [lo, lo+10] (max 11 bits per pass -> 2048-entry L1 histogram)
        int hi = lo;
        int limit = std::min(63, lo + 10);
        for (int b = lo; b <= limit; ++b) {
            if ((rem >> b) & 1ULL) hi = b;
        }
        int width = hi - lo + 1;
        passes[n_passes++] = {lo, width};
        uint64_t clear_mask = (width == 64) ? ~0ULL : (((1ULL << width) - 1ULL) << lo);
        rem &= ~clear_mask;
    }

    tmp.resize(n);
    uint64_t* src = a.data();
    uint64_t* dst = tmp.data();
    for (int p = 0; p < n_passes; ++p) {
        const int sh = passes[p].shift;
        const int w = passes[p].width;
        const size_t buckets = size_t(1) << w;
        const uint64_t mask = (1ULL << w) - 1ULL;
        size_t cnt[2048] = {};
        for (size_t i = 0; i < n; ++i) ++cnt[(src[i] >> sh) & mask];
        size_t pref = 0;
        for (size_t b = 0; b < buckets; ++b) {
            size_t c = cnt[b];
            cnt[b] = pref;
            pref += c;
        }
        for (size_t i = 0; i < n; ++i) {
            size_t k = static_cast<size_t>((src[i] >> sh) & mask);
            dst[cnt[k]++] = src[i];
        }
        std::swap(src, dst);
    }
    if (src != a.data()) std::memcpy(a.data(), src, n * sizeof(uint64_t));
}

// MagneticSnap (Sketch Lambdaphone): O(1) open-addressing exact count table for <= 256 uniques;
// aborts losslessly without mutating `a` if > 256 unique keys discovered!
bool magnetic_snap_u64(std::vector<uint64_t>& a) {
    const size_t n = a.size();
    constexpr size_t kCap = 1024;
    constexpr size_t kMask = kCap - 1;
    uint64_t keys[kCap];
    uint32_t counts[kCap] = {};
    uint8_t used[kCap] = {};
    uint64_t uniq[256];
    uint32_t u_cnt = 0;

    for (size_t i = 0; i < n; ++i) {
        uint64_t v = a[i];
        size_t h = static_cast<size_t>((v * 11400714819323198485ULL) >> 54) & kMask;
        while (used[h] && keys[h] != v) h = (h + 1) & kMask;
        if (!used[h]) {
            if (u_cnt >= 256) return false; // lossless abort — input untouched!
            used[h] = 1;
            keys[h] = v;
            counts[h] = 1;
            uniq[u_cnt++] = v;
        } else {
            ++counts[h];
        }
    }
    std::sort(uniq, uniq + u_cnt);
    size_t pos = 0;
    for (uint32_t u = 0; u < u_cnt; ++u) {
        uint64_t v = uniq[u];
        size_t h = static_cast<size_t>((v * 11400714819323198485ULL) >> 54) & kMask;
        while (keys[h] != v) h = (h + 1) & kMask;
        std::fill_n(a.data() + pos, counts[h], v);
        pos += counts[h];
    }
    return true;
}

// ViscousLaminar (Differential/Gradient Lambdaphone): handles sorted, reversed, or nearly-sorted
bool viscous_laminar_u64(std::vector<uint64_t>& a) {
    const size_t n = a.size();
    if (n <= 1) return true;
    size_t inv = 0;
    for (size_t i = 1; i < n; ++i) inv += (a[i] < a[i - 1]);
    if (inv == 0) return true;
    if (inv == n - 1) {
        std::reverse(a.begin(), a.end());
        return true;
    }
    if (inv * 200 < n) {
        size_t moves = 0;
        const size_t limit = n * 4;
        for (size_t i = 1; i < n; ++i) {
            if (a[i] < a[i - 1]) {
                uint64_t v = a[i];
                size_t j = i;
                while (j > 0 && a[j - 1] > v) {
                    a[j] = a[j - 1];
                    --j;
                    if (++moves > limit) {
                        a[j] = v; // lossless permutation preserved!
                        return false;
                    }
                }
                a[j] = v;
            }
        }
        return true;
    }
    return false;
}

// Spectral Stride K-Way Merge (Spectral/Periodic Lambdaphone):
// Specialized branch-tight 2-way merge + general small-K merge (K <= 4).
bool spectral_stride_merge_u64(std::vector<uint64_t>& a, std::vector<uint64_t>& tmp, int K) {
    const size_t n = a.size();
    if (K < 2 || K > 4 || n < static_cast<size_t>(K * 4)) return false;
    for (size_t i = static_cast<size_t>(K); i < n; ++i) {
        if (a[i] < a[i - K]) return false; // lossless abort — not exact K-stride sorted!
    }
    tmp.resize(n);
    if (K == 2) {
        // Fast specialized 2-way strided merge (zero loop overhead, two pointers in registers!)
        size_t i0 = 0, i1 = 1, out_i = 0;
        const uint64_t* src = a.data();
        uint64_t* dst = tmp.data();
        while (i0 < n && i1 < n) {
            uint64_t v0 = src[i0], v1 = src[i1];
            if (v0 <= v1) { dst[out_i++] = v0; i0 += 2; }
            else          { dst[out_i++] = v1; i1 += 2; }
        }
        while (i0 < n) { dst[out_i++] = src[i0]; i0 += 2; }
        while (i1 < n) { dst[out_i++] = src[i1]; i1 += 2; }
        std::memcpy(a.data(), tmp.data(), n * sizeof(uint64_t));
        return true;
    }
    std::array<size_t, 4> idx{};
    int active = 0;
    for (int k = 0; k < K; ++k) {
        idx[k] = static_cast<size_t>(k);
        if (idx[k] < n) ++active;
    }
    size_t out_i = 0;
    while (active > 0) {
        int best_k = -1;
        uint64_t best_v = UINT64_MAX;
        for (int k = 0; k < K; ++k) {
            if (idx[k] < n && (best_k < 0 || a[idx[k]] < best_v)) {
                best_v = a[idx[k]];
                best_k = k;
            }
        }
        tmp[out_i++] = best_v;
        idx[best_k] += static_cast<size_t>(K);
        if (idx[best_k] >= n) --active;
    }
    std::memcpy(a.data(), tmp.data(), n * sizeof(uint64_t));
    return true;
}

// ---------------------------------------------------------------------------
// Generalized N-Lambdaphone Sensor Array
// ---------------------------------------------------------------------------
struct SampleView {
    const uint64_t* raw;
    size_t n;
    std::array<uint64_t, 512> strided;
    size_t m;
};

struct LambdaphoneReading {
    double score;       // [0..1] resonance strength
    int    hint;        // optional integer parameter (e.g. detected stride K or pass count)
    const char* name;
};

using Lambdaphone = std::function<LambdaphoneReading(const SampleView&)>;

SampleView build_sample(const uint64_t* data, size_t n) {
    SampleView sv{};
    sv.raw = data;
    sv.n = n;
    sv.m = std::min<size_t>(512, n);
    if (sv.m == 0) return sv;
    size_t step = std::max<size_t>(1, n / sv.m);
    for (size_t i = 0; i < sv.m; ++i) sv.strided[i] = data[std::min(i * step, n - 1)];
    return sv;
}

std::vector<Lambdaphone> build_lambdaphone_bank() {
    std::vector<Lambdaphone> bank;
    // 0: Differential — Ascending Monotonicity (BOTH local prefix AND global strided -> defeats prefix traps!)
    bank.push_back([](const SampleView& sv) -> LambdaphoneReading {
        size_t m = std::min<size_t>(256, sv.n);
        size_t inv_local = 0, inv_global = 0;
        for (size_t i = 1; i < m; ++i) inv_local += (sv.raw[i] < sv.raw[i - 1]);
        for (size_t i = 1; i < sv.m; ++i) inv_global += (sv.strided[i] < sv.strided[i - 1]);
        double fl = m > 1 ? 1.0 - double(inv_local) / double(m - 1) : 1.0;
        double fg = sv.m > 1 ? 1.0 - double(inv_global) / double(sv.m - 1) : 1.0;
        double f = std::min(fl, fg);
        return {f > 0.98 ? f : 0.0, 0, "diff_asc"};
    });
    // 1: Differential — Descending Reversal (BOTH local AND global strided)
    bank.push_back([](const SampleView& sv) -> LambdaphoneReading {
        size_t m = std::min<size_t>(256, sv.n);
        size_t dec_local = 0, dec_global = 0;
        for (size_t i = 1; i < m; ++i) dec_local += (sv.raw[i] < sv.raw[i - 1]);
        for (size_t i = 1; i < sv.m; ++i) dec_global += (sv.strided[i] < sv.strided[i - 1]);
        double fl = m > 1 ? double(dec_local) / double(m - 1) : 0.0;
        double fg = sv.m > 1 ? double(dec_global) / double(sv.m - 1) : 0.0;
        double f = std::min(fl, fg);
        return {f > 0.98 ? f : 0.0, 1, "diff_desc"};
    });
    // 2: Sketch — O(1) Open-Addressing Cardinality Probe (MagneticSnap, up to 256 uniques)
    bank.push_back([](const SampleView& sv) -> LambdaphoneReading {
        constexpr size_t kCap = 1024;
        constexpr size_t kMask = kCap - 1;
        uint64_t keys[kCap];
        uint8_t used[kCap] = {};
        size_t u = 0;
        for (size_t i = 0; i < sv.m; ++i) {
            uint64_t v = sv.strided[i];
            size_t h = static_cast<size_t>((v * 11400714819323198485ULL) >> 54) & kMask;
            while (used[h] && keys[h] != v) h = (h + 1) & kMask;
            if (!used[h]) {
                if (u >= 256) return {0.0, int(u), "sketch_uniq"};
                used[h] = 1;
                keys[h] = v;
                ++u;
            }
        }
        return {1.0 - double(u) / 256.0, int(u), "sketch_uniq"};
    });
    // 3: Information — Active Bit-Cluster Pass Estimator (counts exact <=11-bit clusters in sample!)
    bank.push_back([](const SampleView& sv) -> LambdaphoneReading {
        if (sv.m == 0) return {0.0, 6, "info_active_bits"};
        uint64_t ref = sv.strided[0], rem = 0;
        for (size_t i = 1; i < sv.m; ++i) rem |= (sv.strided[i] ^ ref);
        int passes = 0;
        while (rem != 0) {
            int lo = std::countr_zero(rem);
            int hi = lo;
            int limit = std::min(63, lo + 10);
            for (int b = lo; b <= limit; ++b) if ((rem >> b) & 1ULL) hi = b;
            int width = hi - lo + 1;
            ++passes;
            uint64_t clear_mask = (width == 64) ? ~0ULL : (((1ULL << width) - 1ULL) << lo);
            rem &= ~clear_mask;
        }
        double savings = 1.0 - double(passes) / 6.0; // relative to 6-pass Radix11!
        return {std::max(0.0, savings), passes, "info_active_bits"};
    });
    // 4: Spectral — Stride-K Interleaved Sorted Streams (checks prefix AND midpoint window!)
    bank.push_back([](const SampleView& sv) -> LambdaphoneReading {
        size_t m = std::min<size_t>(256, sv.n);
        size_t mid = sv.n > 512 ? (sv.n / 2) : 0;
        for (int K : {2, 3, 4}) {
            if (m <= static_cast<size_t>(K * 4)) continue;
            bool ok = true;
            for (size_t i = static_cast<size_t>(K); i < m; ++i) {
                if (sv.raw[i] < sv.raw[i - K]) { ok = false; break; }
            }
            if (ok && mid > static_cast<size_t>(K) && mid + 128 < sv.n) {
                for (size_t i = mid; i < mid + 128; ++i) {
                    if (sv.raw[i] < sv.raw[i - K]) { ok = false; break; }
                }
            }
            if (ok) return {0.99, K, "spectral_stride"};
        }
        return {0.0, 0, "spectral_stride"};
    });
    // 5..15: Additional orthogonal probes to measure exact N=8, 12, 16 overhead curve
    for (int extra = 5; extra < 16; ++extra) {
        bank.push_back([extra](const SampleView& sv) -> LambdaphoneReading {
            double acc = 0.0;
            uint64_t mask = (1ULL << ((extra * 5) % 60)) - 1ULL;
            for (size_t i = 1; i < sv.m; ++i) {
                uint64_t x = sv.strided[i] ^ sv.strided[i - 1];
                acc += double(std::popcount(x & mask));
            }
            return {acc / (64.0 * std::max<size_t>(1, sv.m)), extra, "extra_probe"};
        });
    }
    return bank;
}

enum class Regime { FULL_RADIX11, ACTIVE_RADIX, MAGNETIC_SNAP, VISCOUS_LAMINAR, SPECTRAL_MERGE };

static const char* regime_name(Regime r) {
    switch (r) {
        case Regime::FULL_RADIX11:    return "Radix11";
        case Regime::ACTIVE_RADIX:    return "ActiveRadix";
        case Regime::MAGNETIC_SNAP:   return "MagneticSnap";
        case Regime::VISCOUS_LAMINAR: return "ViscousLaminar";
        case Regime::SPECTRAL_MERGE:  return "SpectralMerge";
    }
    return "?";
}

void sort_with_lambdaphones(
    std::vector<uint64_t>& a,
    std::vector<uint64_t>& tmp,
    const std::vector<Lambdaphone>& bank,
    int N_active,
    double& out_probe_us,
    Regime& out_regime
) {
    auto tp0 = Clock::now();
    SampleView sv = build_sample(a.data(), a.size());
    std::array<LambdaphoneReading, 16> rd{};
    for (int k = 0; k < N_active; ++k) rd[k] = bank[k](sv);
    out_probe_us = us_since(tp0);

    if (N_active >= 2 && (rd[0].score > 0.98 || rd[1].score > 0.98)) {
        if (viscous_laminar_u64(a)) { out_regime = Regime::VISCOUS_LAMINAR; return; }
    }
    if (N_active >= 3 && rd[2].score >= 0.5) {
        if (magnetic_snap_u64(a)) { out_regime = Regime::MAGNETIC_SNAP; return; }
    }
    // Cost-model gate: fire Spectral K-way merge when K <= 4 AND Radix would need >= 5 passes
    if (N_active >= 5 && rd[4].score > 0.95 && rd[4].hint <= 4 && rd[3].hint >= 5) {
        if (spectral_stride_merge_u64(a, tmp, rd[4].hint)) {
            out_regime = Regime::SPECTRAL_MERGE;
            return;
        }
    }
    // Active-Bit Cluster Radix when < 6 passes needed (strictly beats 6-pass Radix11!)
    if (N_active >= 4 && rd[3].hint < 6) {
        radix_active_clusters_u64(a, tmp);
        out_regime = Regime::ACTIVE_RADIX;
        return;
    }
    radix11_full_u64(a, tmp);
    out_regime = Regime::FULL_RADIX11;
}

std::vector<uint64_t> make_dataset(const std::string& kind, size_t n) {
    std::mt19937_64 rng(20261215);
    std::vector<uint64_t> v(n);
    if (kind == "uniform_u64") {
        for (auto& x : v) x = rng();
    } else if (kind == "timestamps_us_7d") {
        // Synthetic microsecond timestamps over a 7-day window (~40 active bits -> 4 passes vs 6/8!)
        uint64_t base = 1787000000000000ULL;
        std::uniform_int_distribution<uint64_t> dist(0, 7ULL * 86400ULL * 1000000ULL);
        for (auto& x : v) x = base + dist(rng);
    } else if (kind == "gps_packed_1m") {
        // Synthetic regional lat/lon quantized to ~1m (bits 0..17 + bits 32..49 -> 4 cluster passes!)
        uint64_t base = 0x4750000012200000ULL;
        std::uniform_int_distribution<uint64_t> dlat(0, (1ULL << 18) - 1);
        std::uniform_int_distribution<uint64_t> dlon(0, (1ULL << 18) - 1);
        for (auto& x : v) x = base | (dlat(rng) << 32) | dlon(rng);
    } else if (kind == "few_unique_32") {
        std::array<uint64_t, 32> pool{};
        for (auto& p : pool) p = rng();
        std::uniform_int_distribution<size_t> d(0, 31);
        for (auto& x : v) x = pool[d(rng)];
    } else if (kind == "nearly_sorted") {
        for (size_t i = 0; i < n; ++i) v[i] = 1787000000000000ULL + i * 1000ULL;
        std::uniform_int_distribution<size_t> d(0, n - 1);
        for (size_t s = 0; s < n / 500; ++s) {
            size_t i = d(rng);
            if (i + 1 < n) std::swap(v[i], v[i + 1]);
        }
    } else if (kind == "interleaved_2streams") {
        // 2 full-64-bit sorted streams interleaved (all 64 bits active -> Radix11 needs 6 passes)
        std::array<uint64_t, 2> cur{0x0000100000000000ULL, 0x0000200000000000ULL};
        std::uniform_int_distribution<uint64_t> step(1, (1ULL << 42));
        for (size_t i = 0; i < n; ++i) {
            int k = int(i & 1);
            cur[k] += step(rng);
            v[i] = cur[k];
        }
    } else if (kind == "interleaved_8streams") {
        // 8 sorted timestamp streams interleaved round-robin (~41 active bits -> 4 cluster passes)
        std::array<uint64_t, 8> cur{};
        for (int k = 0; k < 8; ++k) cur[k] = 1787000000000000ULL + k * 5000000ULL;
        std::uniform_int_distribution<uint64_t> step(100000, 5000000);
        for (size_t i = 0; i < n; ++i) {
            int k = int(i & 7);
            cur[k] += step(rng);
            v[i] = cur[k];
        }
    } else if (kind == "adversarial_trap") {
        // First 512 elements strictly sorted [0..511], rest uniform 64-bit random!
        for (size_t i = 0; i < std::min<size_t>(512, n); ++i) v[i] = i;
        for (size_t i = 512; i < n; ++i) v[i] = rng();
    }
    return v;
}

} // namespace

int main() {
    const size_t N = 2'000'000;
    constexpr int REPS = 5;
    auto bank = build_lambdaphone_bank();
    const std::vector<std::string> kinds = {
        "uniform_u64",
        "timestamps_us_7d",
        "gps_packed_1m",
        "few_unique_32",
        "nearly_sorted",
        "interleaved_2streams",
        "interleaved_8streams",
        "adversarial_trap",
    };

    std::printf("=== N-LAMBDAPHONE SORT BENCHMARK (N=%zu uint64, MEDIAN of %d reps, -O2, 1T, M1 Max) ===\n", N, REPS);
    std::printf("%-20s | %8s | %8s | %8s | %8s | %8s | %8s | %8s | %-28s\n",
                "Dataset", "std:sort", "stable", "Radix8", "Radix11", "Eido-4", "Lambda-5", "Lambda16", "Regime / Lift vs Best Base");
    std::printf("-------------------------------------------------------------------------------------------------------------------------------\n");

    std::vector<uint64_t> tmp(N);
    for (const auto& kind : kinds) {
        auto orig = make_dataset(kind, N);
        auto ref = orig;
        std::sort(ref.begin(), ref.end());

        auto bench_fn = [&](auto&& fn) {
            std::vector<double> times;
            times.reserve(REPS);
            for (int r = 0; r < REPS; ++r) {
                auto a = orig;
                auto ts = Clock::now();
                fn(a);
                times.push_back(ms_since(ts));
                if (a != ref) { std::fprintf(stderr, "MISMATCH on %s!\n", kind.c_str()); std::abort(); }
            }
            return median_of(times);
        };

        double ms_std    = bench_fn([](auto& a) { std::sort(a.begin(), a.end()); });
        double ms_stable = bench_fn([](auto& a) { std::stable_sort(a.begin(), a.end()); });
        double ms_r8     = bench_fn([&](auto& a) { radix8_full_u64(a, tmp); });
        double ms_r11    = bench_fn([&](auto& a) { radix11_full_u64(a, tmp); });

        double p4 = 0, p5 = 0, p16 = 0;
        Regime r4 = Regime::FULL_RADIX11, r5 = Regime::FULL_RADIX11, r16 = Regime::FULL_RADIX11;
        double ms_e4  = bench_fn([&](auto& a) { sort_with_lambdaphones(a, tmp, bank, 4, p4, r4); });
        double ms_l5  = bench_fn([&](auto& a) { sort_with_lambdaphones(a, tmp, bank, 5, p5, r5); });
        double ms_l16 = bench_fn([&](auto& a) { sort_with_lambdaphones(a, tmp, bank, 16, p16, r16); });

        double best_base = std::min({ms_std, ms_stable, ms_r8, ms_r11});
        std::printf("%-20s | %6.2fms | %6.2fms | %6.2fms | %6.2fms | %6.2fms | %6.2fms | %6.2fms | %-14s %.2fx (p5=%.1fus)\n",
                    kind.c_str(), ms_std, ms_stable, ms_r8, ms_r11, ms_e4, ms_l5, ms_l16,
                    regime_name(r5), best_base / ms_l5, p5);
    }

    std::printf("\n=== SMALL-ARRAY PROBE OVERHEAD KNEE (N=4,096 uint64, 500 reps) ===\n");
    auto small_orig = make_dataset("timestamps_us_7d", 4096);
    std::vector<uint64_t> small_tmp(4096);
    std::vector<double> base_small_us;
    for (int r = 0; r < 200; ++r) {
        auto a = small_orig;
        auto tp = Clock::now();
        radix11_full_u64(a, small_tmp);
        base_small_us.push_back(us_since(tp));
    }
    double small_r11_med = median_of(base_small_us);
    std::printf("  Baseline Radix11(4,096) median = %.2f us\n", small_r11_med);
    for (int n_lp : {1, 2, 4, 5, 8, 12, 16}) {
        double sum_us = 0.0;
        for (int r = 0; r < 500; ++r) {
            auto tp = Clock::now();
            SampleView sv = build_sample(small_orig.data(), small_orig.size());
            volatile double sink = 0.0;
            for (int k = 0; k < n_lp; ++k) sink += bank[k](sv).score;
            sum_us += us_since(tp);
        }
        double avg = sum_us / 500.0;
        std::printf("  N_lambdaphones=%2d -> avg probe = %6.2f us (%.2f%% of Radix11-4K)\n",
                    n_lp, avg, 100.0 * avg / small_r11_med);
    }
    return 0;
}

