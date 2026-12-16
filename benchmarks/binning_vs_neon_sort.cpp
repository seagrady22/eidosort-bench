// Frequency-Binning vs ARM64 NEON SIMD vs Circle Sort vs Wave-FFT Spectrometer Sort (C++20)
// Compares:
//   1. Exact Frequency Binning                 O(N + U)
//   2. Bottom-Up Cascaded Binning (LSD Radix)  O(N * log_256(U)) = O(N) for 32-bit natural numbers
//   3. Top-Down MSD Cascade + NEON Leaf Hybrid O(N) in-place 256-bucket American Flag + NEON <=64
//   4. ARM64 NEON SIMD Sort (<arm_neon.h>)     O(N log N) (scalar fallback on non-ARM64 hosts)
//   5. std::sort (Introsort)                   O(N log N)
//   6. Circle Sort (antipodal swaps)           O(N log^2 N) worst-case
//   7. Wave-FFT Spectrometer Sort              O(N * U + U log U)
//
// Bit-exact verification (`got == ref`) against std::sort on every workload.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <vector>

#if defined(__aarch64__) || defined(__ARM_NEON)
#include <arm_neon.h>
#define HAS_ARM_NEON 1
#else
#define HAS_ARM_NEON 0
#endif

namespace {

using Clock = std::chrono::steady_clock;

constexpr double kPi = 3.14159265358979323846;

static double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

static std::vector<uint32_t> make_unordered(size_t n, uint32_t range, uint64_t seed) {
    std::vector<uint32_t> a(n);
    uint64_t rng = seed;
    for (size_t i = 0; i < n; ++i) {
        rng ^= rng >> 12;
        rng ^= rng << 25;
        rng ^= rng >> 27;
        uint32_t r = static_cast<uint32_t>((rng * 2685821657736338717ULL) >> 32);
        a[i] = range ? (r % range) : r;
    }
    return a;
}

// -----------------------------------------------------------------
// 1. Circle Sort (antipodal compare-swap passes) — O(N log^2 N) worst
// -----------------------------------------------------------------
static bool circle_pass(uint32_t* a, size_t lo, size_t hi) {
    bool swapped = false;
    if (lo == hi) return false;
    size_t l = lo, r = hi;
    while (l < r) {
        if (a[l] > a[r]) {
            std::swap(a[l], a[r]);
            swapped = true;
        }
        ++l;
        --r;
    }
    if (l == r && l + 1 <= hi && a[l] > a[l + 1]) {
        std::swap(a[l], a[l + 1]);
        swapped = true;
    }
    size_t mid = (hi - lo) / 2;
    bool left = circle_pass(a, lo, lo + mid);
    bool right = circle_pass(a, lo + mid + 1, hi);
    return swapped || left || right;
}

static void circle_sort(std::vector<uint32_t>& a) {
    if (a.size() < 2) return;
    while (circle_pass(a.data(), 0, a.size() - 1)) {}
}

// -----------------------------------------------------------------
// 2. ARM64 NEON SIMD Sort (4x4 network + NEON bitonic merge) — O(N log N)
// -----------------------------------------------------------------
#if HAS_ARM_NEON
static inline void neon_minmax(uint32x4_t& a, uint32x4_t& b) {
    uint32x4_t lo = vminq_u32(a, b);
    uint32x4_t hi = vmaxq_u32(a, b);
    a = lo;
    b = hi;
}

static inline void neon_bitonic_merge_8(uint32x4_t& a, uint32x4_t& b) {
    uint32x4_t br = vrev64q_u32(b);
    b = vextq_u32(br, br, 2);
    neon_minmax(a, b);

    uint32x4_t a_sw2 = vextq_u32(a, a, 2);
    uint32x4_t b_sw2 = vextq_u32(b, b, 2);
    a = vcombine_u32(vget_low_u32(vminq_u32(a, a_sw2)), vget_high_u32(vmaxq_u32(a, a_sw2)));
    b = vcombine_u32(vget_low_u32(vminq_u32(b, b_sw2)), vget_high_u32(vmaxq_u32(b, b_sw2)));

    uint32x4_t a_sw1 = vrev64q_u32(a);
    uint32x4_t b_sw1 = vrev64q_u32(b);
    a = vtrn1q_u32(vminq_u32(a, a_sw1), vmaxq_u32(a, a_sw1));
    b = vtrn1q_u32(vminq_u32(b, b_sw1), vmaxq_u32(b, b_sw1));
}

static inline void neon_sort_16(uint32_t* p) {
    uint32x4_t r0 = vld1q_u32(p + 0);
    uint32x4_t r1 = vld1q_u32(p + 4);
    uint32x4_t r2 = vld1q_u32(p + 8);
    uint32x4_t r3 = vld1q_u32(p + 12);

    neon_minmax(r0, r1);
    neon_minmax(r2, r3);
    neon_minmax(r0, r2);
    neon_minmax(r1, r3);
    neon_minmax(r1, r2);

    uint32x4x2_t t01 = vtrnq_u32(r0, r1);
    uint32x4x2_t t23 = vtrnq_u32(r2, r3);
    r0 = vcombine_u32(vget_low_u32(t01.val[0]), vget_low_u32(t23.val[0]));
    r1 = vcombine_u32(vget_low_u32(t01.val[1]), vget_low_u32(t23.val[1]));
    r2 = vcombine_u32(vget_high_u32(t01.val[0]), vget_high_u32(t23.val[0]));
    r3 = vcombine_u32(vget_high_u32(t01.val[1]), vget_high_u32(t23.val[1]));

    neon_bitonic_merge_8(r0, r1);
    neon_bitonic_merge_8(r2, r3);

    auto rev4 = [](uint32x4_t v) {
        uint32x4_t r = vrev64q_u32(v);
        return vextq_u32(r, r, 2);
    };
    auto finish4 = [](uint32x4_t v) {
        uint32x4_t sw2 = vextq_u32(v, v, 2);
        v = vcombine_u32(vget_low_u32(vminq_u32(v, sw2)), vget_high_u32(vmaxq_u32(v, sw2)));
        uint32x4_t sw1 = vrev64q_u32(v);
        return vtrn1q_u32(vminq_u32(v, sw1), vmaxq_u32(v, sw1));
    };

    uint32x4_t b0 = rev4(r3);
    uint32x4_t b1 = rev4(r2);
    neon_minmax(r0, b0);
    neon_minmax(r1, b1);
    neon_minmax(r0, r1);
    neon_minmax(b0, b1);

    vst1q_u32(p + 0, finish4(r0));
    vst1q_u32(p + 4, finish4(r1));
    vst1q_u32(p + 8, finish4(b0));
    vst1q_u32(p + 12, finish4(b1));
}

static inline void neon_merge_runs(const uint32_t* a, size_t na,
                                   const uint32_t* b, size_t nb,
                                   uint32_t* out) {
    size_t i = 0, j = 0, k = 0;
    if (na >= 4 && nb >= 4) {
        uint32x4_t va = vld1q_u32(a); i = 4;
        uint32x4_t vb = vld1q_u32(b); j = 4;
        while (true) {
            neon_bitonic_merge_8(va, vb);
            vst1q_u32(out + k, va);
            k += 4;
            if (i >= na || j >= nb) break;
            if (a[i] <= b[j]) {
                if (i + 4 <= na) { va = vld1q_u32(a + i); i += 4; }
                else break;
            } else {
                if (j + 4 <= nb) { va = vld1q_u32(b + j); j += 4; }
                else break;
            }
        }
        uint32_t rem[4];
        vst1q_u32(rem, vb);
        size_t r = 0;
        while (r < 4 || i < na || j < nb) {
            uint32_t v_r = r < 4 ? rem[r] : UINT32_MAX;
            uint32_t v_a = i < na ? a[i] : UINT32_MAX;
            uint32_t v_b = j < nb ? b[j] : UINT32_MAX;
            if (v_r <= v_a && v_r <= v_b) { out[k++] = rem[r++]; }
            else if (v_a <= v_b)          { out[k++] = a[i++]; }
            else                          { out[k++] = b[j++]; }
        }
        return;
    }
    while (i < na && j < nb) out[k++] = (a[i] <= b[j]) ? a[i++] : b[j++];
    while (i < na) out[k++] = a[i++];
    while (j < nb) out[k++] = b[j++];
}

static void neon_simd_sort(std::vector<uint32_t>& a) {
    const size_t n = a.size();
    if (n < 2) return;
    size_t i = 0;
    for (; i + 16 <= n; i += 16) neon_sort_16(a.data() + i);
    if (i < n) std::sort(a.data() + i, a.data() + n);

    std::vector<uint32_t> tmp(n);
    uint32_t* src = a.data();
    uint32_t* dst = tmp.data();
    for (size_t width = 16; width < n; width <<= 1) {
        for (size_t left = 0; left < n; left += 2 * width) {
            size_t mid = std::min(left + width, n);
            size_t right = std::min(left + 2 * width, n);
            if (mid < right) {
                neon_merge_runs(src + left, mid - left, src + mid, right - mid, dst + left);
            } else {
                std::copy(src + left, src + right, dst + left);
            }
        }
        std::swap(src, dst);
    }
    if (src != a.data()) std::copy(src, src + n, a.data());
}
#else
static void neon_simd_sort(std::vector<uint32_t>& a) {
    std::stable_sort(a.begin(), a.end());
}
#endif

// -----------------------------------------------------------------
// 3. Exact Frequency-Binning Sort — O(N + U), zero comparisons
// -----------------------------------------------------------------
static void exact_binning_sort(std::vector<uint32_t>& a, uint32_t universe_u) {
    std::vector<uint32_t> bins(universe_u, 0);
    for (uint32_t v : a) bins[v]++;
    size_t pos = 0;
    for (uint32_t k = 0; k < universe_u; ++k) {
        uint32_t c = bins[k];
        if (c) {
            std::fill_n(a.data() + pos, c, k);
            pos += c;
        }
    }
}

// -----------------------------------------------------------------
// 4. Cascaded Frequency-Binning = Backhaul 1-Sweep LSD Radix — O(N)
// -----------------------------------------------------------------
static void cascaded_binning_radix_backhaul(std::vector<uint32_t>& a) {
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

// -----------------------------------------------------------------
// 4b. Top-Down MSD Cascade (In-Place American Flag 256-Bucket) + ARM64 NEON Leaf Hybrid
//     Order-preserving 256-bucket hash (`(v >> shift) & 0xFF`), stops early on tiny
//     buckets (<= 64 -> NEON 16-lane sorting network / insertion), and uses a 1-pass
//     offset-shifted Exact Binning fast-path when active span < 65,536!
//     O(N) time, O(1) extra heap (in-place partitioning!).
// -----------------------------------------------------------------
static inline void insertion_sort_u32(uint32_t* a, size_t n) {
    for (size_t i = 1; i < n; ++i) {
        uint32_t v = a[i];
        size_t j = i;
        while (j > 0 && a[j - 1] > v) {
            a[j] = a[j - 1];
            --j;
        }
        a[j] = v;
    }
}

static inline void tiny_neon_leaf_sort(uint32_t* a, size_t n) {
    if (n <= 1) return;
#if HAS_ARM_NEON
    if (n == 16) {
        neon_sort_16(a);
        return;
    }
    if (n > 16) {
        size_t i = 0;
        for (; i + 16 <= n; i += 16) neon_sort_16(a + i);
        if (i < n) insertion_sort_u32(a + i, n - i);
        // Merge the <= 4 sorted 16-element NEON blocks in a tiny stack buffer (n <= 64)
        uint32_t tmp[64];
        uint32_t* src = a;
        uint32_t* dst = tmp;
        for (size_t w = 16; w < n; w <<= 1) {
            for (size_t l = 0; l < n; l += 2 * w) {
                size_t m = std::min(l + w, n);
                size_t r = std::min(l + 2 * w, n);
                if (m < r) neon_merge_runs(src + l, m - l, src + m, r - m, dst + l);
                else std::copy(src + l, src + r, dst + l);
            }
            std::swap(src, dst);
        }
        if (src != a) std::copy(src, src + n, a);
        return;
    }
#endif
    insertion_sort_u32(a, n);
}

static void msd_american_flag_neon(uint32_t* a, size_t n, int shift) {
    if (n <= 64) {
        tiny_neon_leaf_sort(a, n);
        return;
    }
    size_t count[256] = {};
    for (size_t i = 0; i < n; ++i) count[(a[i] >> shift) & 0xFFu]++;

    // Early-out if all elements share this byte (skip straight to next lower octave!)
    size_t start[256];
    size_t next[256];
    size_t end[256];
    size_t sum = 0;
    for (int b = 0; b < 256; ++b) {
        if (count[b] == n) {
            if (shift > 0) msd_american_flag_neon(a, n, shift - 8);
            return;
        }
        start[b] = sum;
        next[b] = sum;
        sum += count[b];
        end[b] = sum;
    }

    // In-place cycle-leader permutation (American Flag Sort — zero O(N) auxiliary buffer!)
    for (int b = 0; b < 256; ++b) {
        while (next[b] < end[b]) {
            uint32_t v = a[next[b]];
            int dest = static_cast<int>((v >> shift) & 0xFFu);
            if (dest == b) {
                next[b]++;
                continue;
            }
            while (dest != b) {
                uint32_t displaced = a[next[dest]];
                a[next[dest]++] = v;
                v = displaced;
                dest = static_cast<int>((v >> shift) & 0xFFu);
            }
            a[next[b]++] = v;
        }
    }

    if (shift == 0) return;
    for (int b = 0; b < 256; ++b) {
        size_t len = end[b] - start[b];
        if (len > 1) msd_american_flag_neon(a + start[b], len, shift - 8);
    }
}

static void tiered_msd_cascade_neon_sort(std::vector<uint32_t>& a) {
    const size_t n = a.size();
    if (n <= 64) {
        tiny_neon_leaf_sort(a.data(), n);
        return;
    }
    // Single-pass tiered connector: inspect active range [lo, hi] and bit-span diff_or
    uint32_t lo = a[0], hi = a[0], diff_or = 0;
    for (size_t i = 1; i < n; ++i) {
        uint32_t v = a[i];
        if (v < lo) lo = v;
        if (v > hi) hi = v;
        diff_or |= (v ^ a[0]);
    }
    if (diff_or == 0) return;

    // Tier 1 connector: if offset-compressed span fits L2 cache (<= 65,536), jump to 1-pass Exact Binning!
    uint64_t span = static_cast<uint64_t>(hi) - static_cast<uint64_t>(lo) + 1ULL;
    if (span <= 65536ULL && n >= span * 2ULL) {
        std::vector<uint32_t> bins(static_cast<size_t>(span), 0);
        for (uint32_t v : a) bins[v - lo]++;
        size_t pos = 0;
        for (uint32_t k = 0; k < static_cast<uint32_t>(span); ++k) {
            uint32_t c = bins[k];
            if (c) {
                std::fill_n(a.data() + pos, c, lo + k);
                pos += c;
            }
        }
        return;
    }

    // Tier 2 connector: jump straight to the highest active byte octave (skip dead top bytes!)
    int top_shift = 24;
    while (top_shift > 0 && ((diff_or >> top_shift) & 0xFFu) == 0) top_shift -= 8;
    msd_american_flag_neon(a.data(), n, top_shift);
}

// -----------------------------------------------------------------
// 5. Wave-Superposition FFT Spectrometer Sort — O(N*U + U log U)
// -----------------------------------------------------------------
static void fft_radix2(std::vector<std::complex<double>>& x) {
    const size_t n = x.size();
    for (size_t i = 1, j = 0; i < n; ++i) {
        size_t bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) std::swap(x[i], x[j]);
    }
    for (size_t len = 2; len <= n; len <<= 1) {
        double ang = -2.0 * kPi / static_cast<double>(len);
        std::complex<double> wlen(std::cos(ang), std::sin(ang));
        for (size_t i = 0; i < n; i += len) {
            std::complex<double> w(1.0, 0.0);
            for (size_t k = 0; k < len / 2; ++k) {
                auto u = x[i + k];
                auto v = x[i + k + len / 2] * w;
                x[i + k] = u + v;
                x[i + k + len / 2] = u - v;
                w *= wlen;
            }
        }
    }
}

static void fft_spectrometer_sort(std::vector<uint32_t>& a, uint32_t universe_u) {
    std::vector<std::complex<double>> wave(universe_u, {0.0, 0.0});
    const double two_pi_over_u = 2.0 * kPi / static_cast<double>(universe_u);
    for (size_t t = 0; t < universe_u; ++t) {
        double re = 0.0, im = 0.0;
        const double base = two_pi_over_u * static_cast<double>(t);
        for (uint32_t v : a) {
            double ang = base * static_cast<double>(v);
            re += std::cos(ang);
            im += std::sin(ang);
        }
        wave[t] = {re, im};
    }
    fft_radix2(wave);
    size_t pos = 0;
    const double inv_u = 1.0 / static_cast<double>(universe_u);
    for (uint32_t k = 0; k < universe_u; ++k) {
        long count = std::lround(wave[k].real() * inv_u);
        for (long c = 0; c < count && pos < a.size(); ++c) a[pos++] = k;
    }
}

static void verify(const std::vector<uint32_t>& got, const std::vector<uint32_t>& ref, const char* name) {
    if (got != ref) {
        std::cerr << "MISMATCH in " << name << "!\n";
        std::exit(1);
    }
}

} // namespace

int main() {
    std::cout << std::fixed << std::setprecision(3);
    const char* simd_label = HAS_ARM_NEON
        ? "ARM64 NEON SIMD Sort (O(N log N))"
        : "std::stable_sort fallback (non-ARM64)";

    for (uint32_t nu : {256u, 1024u, 4096u}) {
        auto src = make_unordered(nu, nu, 0x9e3779b97f4a7c15ULL ^ nu);
        auto ref = src;
        std::sort(ref.begin(), ref.end());

        std::cout << "\n=== Small Scale (N=" << nu << ", U=" << nu << ") ===\n";
        auto run = [&](const char* label, auto fn) {
            auto v = src;
            auto t0 = Clock::now();
            fn(v);
            double ms = ms_since(t0);
            verify(v, ref, label);
            std::cout << "  " << std::left << std::setw(38) << label << std::right << std::setw(10) << ms << " ms  [OK]\n";
        };
        run("Exact Binning (O(N+U))", [&](auto& v){ exact_binning_sort(v, nu); });
        run("Cascaded Binning / Backhaul Radix", cascaded_binning_radix_backhaul);
        run("Tiered MSD Cascade + NEON Hybrid", tiered_msd_cascade_neon_sort);
        run(simd_label, neon_simd_sort);
        run("std::sort Introsort (O(N log N))", [](auto& v){ std::sort(v.begin(), v.end()); });
        run("Circle Sort (O(N log^2 N))", circle_sort);
        run("Wave-FFT Spectrometer (O(NU+UlogU))", [&](auto& v){ fft_spectrometer_sort(v, nu); });
    }

    const size_t N1 = 1'000'000;
    struct Case { const char* name; uint32_t u; };
    Case cases[] = {
        {"N=1M, U=1,024 (10-bit, L1 bins)",     1024},
        {"N=1M, U=65,536 (16-bit, L2 bins)",    65536},
        {"N=1M, U=1,000,000 (20-bit, L3 bins)", 1000000},
        {"N=1M, U=4.29B (full 32-bit random)",  0},
    };
    for (auto& c : cases) {
        auto src = make_unordered(N1, c.u, 0x517cc1b727220a95ULL ^ c.u);
        auto ref = src;
        std::sort(ref.begin(), ref.end());
        std::cout << "\n=== " << c.name << " ===\n";
        auto run = [&](const char* label, auto fn) {
            double times[3];
            for (int r = 0; r < 3; ++r) {
                auto v = src;
                auto t0 = Clock::now();
                fn(v);
                times[r] = ms_since(t0);
                if (r == 0) verify(v, ref, label);
            }
            std::sort(times, times + 3);
            std::cout << "  " << std::left << std::setw(38) << label << std::right << std::setw(10) << times[1] << " ms  [OK]\n";
        };
        if (c.u > 0) {
            run("Exact Binning (O(N+U))", [&](auto& v){ exact_binning_sort(v, c.u); });
        } else {
            std::cout << "  " << std::left << std::setw(38) << "Exact Binning (O(N+U))"
                      << std::right << std::setw(10) << "N/A" << "      [needs 16 GB table for U=2^32!]\n";
        }
        run("Cascaded Binning / Backhaul Radix", cascaded_binning_radix_backhaul);
        run("Tiered MSD Cascade + NEON Hybrid", tiered_msd_cascade_neon_sort);
        run(simd_label, neon_simd_sort);
        run("std::sort Introsort (O(N log N))", [](auto& v){ std::sort(v.begin(), v.end()); });
    }

    std::cout << "\n=== Scaling Proof (Full 32-bit U=2^32: O(N) vs O(N log N)) ===\n";
    for (size_t n : {1'000'000ul, 5'000'000ul, 20'000'000ul}) {
        auto src = make_unordered(n, 0, 0xdeadbeefULL ^ n);
        auto v1 = src, v2 = src, v3 = src, v4 = src;
        auto t0 = Clock::now(); cascaded_binning_radix_backhaul(v1); double m_rad = ms_since(t0);
        auto t1 = Clock::now(); tiered_msd_cascade_neon_sort(v2);    double m_msd = ms_since(t1);
        auto t2 = Clock::now(); neon_simd_sort(v3);                  double m_neo = ms_since(t2);
        auto t3 = Clock::now(); std::sort(v4.begin(), v4.end());     double m_std = ms_since(t3);
        verify(v1, v4, "radix"); verify(v2, v4, "msd+neon"); verify(v3, v4, "neon");
        std::cout << "  N=" << std::setw(8) << n
                  << " | LSD Radix: " << std::setw(7) << m_rad << " ms (" << (m_rad * 1e6 / n) << " ns)"
                  << " | MSD+NEON (in-place): " << std::setw(7) << m_msd << " ms (" << (m_msd * 1e6 / n) << " ns)"
                  << " | NEON: " << std::setw(7) << m_neo << " ms"
                  << " | std::sort: " << std::setw(7) << m_std << " ms\n";
    }
    return 0;
}
