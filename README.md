# eidosort-bench

**N-Eidophone / N-Lambdaphone Operator-Substitution Sorting, Backhaul 1-Sweep LSD Radix, and Frequency-Binning vs ARM64 NEON SIMD Benchmarks (C++20, zero external dependencies).**

A companion laboratory to [Prism](https://prismhz.dev) exploring how **frequency-domain / structural probes** ("Lambdaphones") and **exact/cascaded binning** beat general-purpose comparison sorts (`std::sort`, ARM64 NEON SIMD bitonic/merge networks, Circle Sort) across real-world structured and random integer workloads — with bit-exact verification (`got == std::sort`) and lossless fallback on adversarial inputs.

> **Full Theory, Hardware Physics & Layman's Guide:** See [`docs/SORTING_NOTES.md`](docs/SORTING_NOTES.md) for the complete reference covering Exact Binning → Cascade, Apple M1 Max L1/TLB limits, the 5 regimes that break Cascade (Fusion/SWAR, Entropy/Runs, vEB Prefix-Jump, 11-bit Cache Radix, and the open Word-RAM $O(N)$ problem), and worked `[1, 2, 3, 4]` / `[1, 4, 2, 3]` examples.

---

## Quick Start

```bash
make all     # compiles all 3 C++20 benchmarks (-Wall -Wextra, auto-enables -mcpu=native on ARM64)
make bench   # runs full benchmark suite with bit-exact verification
```

---

## Included Benchmarks

| File | What It Benchmarks | Key Algorithms |
|---|---|---|
| [`benchmarks/nlambdaphone_sort_bench.cpp`](benchmarks/nlambdaphone_sort_bench.cpp) | **N-Eidophone / N-Lambdaphone Operator-Substitution Sort** (`N = 2,000,000` `uint64_t`, 8 regimes including `adversarial_trap`, plus `N = 4,096` probe-overhead knee) | `ActiveRadix` (active-bit cluster planner), `MagneticSnap` (open-addressing count snap), `ViscousLaminar` (guarded inversion pass), `SpectralMerge` (K-stride stream merge), `Radix8`, `Radix11`, `std::sort`, `std::stable_sort` |
| [`benchmarks/backhaul_sort_bench.cpp`](benchmarks/backhaul_sort_bench.cpp) | **Backhaul 1-Sweep & Pipelined LSD Radix** (`N = 20,000,000` `uint32_t`, `76 MB`, uniform + structured shared-prefix keys + fused sort-reduction) | Standard LSD Radix (`8N` reads) vs Pipelined Backhaul (`5N` reads) vs 1-Sweep Multi-Histogram Backhaul (skips constant octaves) vs `std::sort` |
| [`benchmarks/binning_vs_neon_sort.cpp`](benchmarks/binning_vs_neon_sort.cpp) | **Frequency Binning vs Top-Down MSD + NEON Hybrid vs ARM64 NEON SIMD vs Circle Sort vs Wave-FFT Spectrometer** across `N = 256 .. 20M` and universes `U = 256 .. 2^32` | Exact Binning `O(N+U)`, Bottom-Up Cascaded Binning (Backhaul LSD) `O(N)`, In-Place Top-Down MSD Cascade + ARM64 NEON Leaf Hybrid (`<= 64` -> NEON, `<= 65K` span -> 1-pass exact bin), ARM64 `<arm_neon.h>` SIMD `O(N log N)`, Circle Sort `O(N log^2 N)`, literal Wave-FFT Spectrometer `O(N*U + U log U)` |

---

## Complexity Summary (Unordered Integers in `[0, U)`)

| Algorithm | Time | Extra Space | Behavior |
|---|---|---|---|
| **Exact Frequency Binning** (`bins[A[i]]++`) | `O(N + U)` | `O(U)` | Zero comparisons; fastest by an order of magnitude while `U` fits in L1/L2 cache; infeasible at `U = 2^32` (`16 GB` table). |
| **Cascaded Binning (Bottom-Up LSD Radix)** | `O(N * log_B(U))` = `O(N)` | `O(N + B)` | L1-resident `256`- or `2,048`-bin passes across active bit clusters; streaming sequential writes; flat `~5 ns/item` up to `2^64`. |
| **Tiered Top-Down MSD Cascade + NEON Hybrid** | `O(N)` | `O(1)` extra heap | Single-pass connector (`<= 65K` span -> 1-pass exact bin), else in-place American Flag 256-bucket order-preserving hash + NEON `<= 64` leaves (`2×–4×` faster than pure NEON/std::sort with zero `O(N)` buffer). |
| **N-Lambdaphone Operator Dispatch** (`Lambda-5`) | `O(N)` best / `O(N)` fallback | `O(N)` | `~3 µs` probe dispatches `MagneticSnap`, `ViscousLaminar`, `SpectralMerge`, `ActiveRadix`, or lossless `Radix11` fallback. |
| **ARM64 NEON SIMD Sort** (`vminq`/`vmaxq`) | `O(N log N)` | `O(N)` | Vectorized comparison sort; completely independent of universe `U`. |
| **`std::sort`** (Introsort) | `O(N log N)` | `O(log N)` | General-purpose comparison baseline. |
| **Circle Sort** | `O(N log^2 N)` worst | `O(log N)` | Recursive antipodal compare-swap passes. |
| **Wave-FFT Spectrometer** (`sum e^{2pi i A[i] t / U} -> FFT`) | `O(N * U + U log U)` | `O(U)` | Proves literal wave-superposition FFT sorting works bit-exactly, and measures its `O(N*U)` software cost wall. |

---

## Reference Results (Apple M1 Max, Single-Threaded, `-O2`/`-O3`)

Full raw output: [`results/m1_max_baseline.txt`](results/m1_max_baseline.txt)

### 1. N-Lambdaphone Operator-Substitution Matrix (`N = 2,000,000 uint64_t`, median of 5)

| Dataset | `std::sort` | `Radix11` | `Eido-4` | `Lambda-5` | Selected Regime | Lift vs Best Base |
|---|---:|---:|---:|---:|---|---:|
| `uniform_u64` | `118.39 ms` | `17.38 ms` | `17.40 ms` | `17.69 ms` | `Radix11` | `0.98×` (`4.0 µs` probe) |
| `timestamps_us_7d` | `119.10 ms` | `31.79 ms` | `11.86 ms` | **`11.92 ms`** | `ActiveRadix` | **`2.67×`** (`2.9 µs` probe) |
| `gps_packed_1m` | `118.70 ms` | `28.35 ms` | `11.63 ms` | **`11.79 ms`** | `ActiveRadix` | **`2.41×`** (`3.2 µs` probe) |
| `few_unique_32` | `30.48 ms` | `47.76 ms` | `3.61 ms` | **`2.32 ms`** | `MagneticSnap` | **`13.16×`** (`2.1 µs` probe) |
| `nearly_sorted` | `8.56 ms` | `37.94 ms` | `1.16 ms` | **`1.15 ms`** | `ViscousLaminar` | **`7.44×`** (`2.8 µs` probe) |
| `interleaved_2streams` | `35.37 ms` | `17.82 ms` | `17.62 ms` | **`5.25 ms`** | `SpectralMerge` | **`3.40×`** (`7.1 µs` probe) |
| `interleaved_8streams` | `64.36 ms` | `30.39 ms` | `11.79 ms` | **`11.65 ms`** | `ActiveRadix` | **`2.61×`** (`3.2 µs` probe) |
| `adversarial_trap` | `117.55 ms` | `17.45 ms` | `17.94 ms` | `19.06 ms` | `Radix11` (fallback) | `0.92×` (`4.1 µs` probe) |

### 2. Frequency Binning vs Top-Down MSD + NEON vs Pure NEON SIMD (`N = 1,000,000 uint32_t`, median of 3)

| Universe `U` | Exact Binning `O(N+U)` | Bottom-Up LSD Radix `O(N)` | Tiered MSD + NEON (in-place) | Pure ARM64 NEON `O(N log N)` | `std::sort` |
|---|---:|---:|---:|---:|---:|
| `U = 1,024` (L1 bins) | **`0.383 ms`** | `4.695 ms` | **`0.510 ms`** *(Tier-1 bin)* | `29.942 ms` | `29.592 ms` |
| `U = 65,536` (L2 bins) | **`1.342 ms`** | `4.108 ms` | **`1.365 ms`** *(Tier-1 bin)* | `29.657 ms` | `49.667 ms` |
| `U = 1,000,000` (L3 bins) | `6.180 ms` | **`4.832 ms`** | `14.074 ms` | `29.832 ms` | `56.074 ms` |
| `U = 4.29B` (32-bit) | `N/A` (`16 GB`) | **`4.362 ms`** | `14.826 ms` | `30.098 ms` | `54.762 ms` |

### 3. Scaling (`U = 2^32`, unordered 32-bit integers)

| `N` | Bottom-Up LSD Radix `O(N)` | Tiered MSD + NEON (in-place) | Pure ARM64 NEON `O(N log N)` | `std::sort` |
|---|---:|---:|---:|---:|
| `1,000,000` | **`4.43 ms`** (`4.43 ns/item`) | `14.09 ms` (`14.09 ns/item`) | `29.59 ms` | `54.60 ms` |
| `5,000,000` | **`23.03 ms`** (`4.61 ns/item`) | `109.03 ms` (`21.81 ns/item`) | `170.46 ms` | `315.48 ms` |
| `20,000,000` | **`104.03 ms`** (`5.20 ns/item`) | `472.26 ms` (`23.61 ns/item`) | `771.06 ms` | `1,367.05 ms` |

> **Silicon takeaway:** The tiered connector hits the Pareto frontier when `U <= 65,536` (`0.51 ms`–`1.37 ms` for 1M items). On full 32-bit random arrays, in-place Top-Down MSD + NEON beats pure NEON (`1.6×–2.1×`) and `std::sort` (`2.9×–3.9×`) with zero `O(N)` buffer, while out-of-place Bottom-Up LSD Radix wins outright (`5.2 ns/item` flat) because sequential streaming writes saturate Apple Silicon memory bandwidth without cycle-leader pointer chasing.

---

## License

[MIT](LICENSE)
