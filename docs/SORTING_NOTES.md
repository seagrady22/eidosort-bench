# Sorting Notes: Exact Binning, Cascade, Hardware Limits & What Beats Cascade

Reference synthesis of the mathematical bounds, Apple M1 Max silicon measurements, worked `[1, 2, 3, 4]` / `[1, 4, 2, 3]` derivations, and plain-English mental models explored alongside [`benchmarks/`](../benchmarks/) and [Prism](https://prismhz.dev).

---

## 1. Plain-English Overview (Layman's Summary)

**Cascade (Radix Sort)** is a brute-force mailroom worker who sorts a stack of mail **one digit at a time, every single time**, never looking up to notice shortcuts.

Four families of algorithms beat it by exploiting the four shortcuts that worker ignores:

1. **Fusion / SWAR — *"Cut out only the columns that differ and glue 4 numbers onto one index card"***
   Instead of sorting 20-digit tracking numbers 20 separate times (when 17 digits are identical), slice out the 3 columns that actually vary, tape 4 shortened numbers side-by-side into one CPU word, and compare all 4 in a single cycle.
2. **Entropy / Runs (`Powersort`, `ViscousLaminar`, `MagneticSnap` / `Hash-Collapse`) — *"Look at the deck before you shuffle it"***
   If a deck is already in 2 neat sorted piles (`[1, 4]` and `[2, 3]`), zipper-merge them once instead of running 8 passes. If 10 million rows contain only 12 unique values, tally the 12 counts in one sweep, sort 12 keys, and unpack.
3. **Prefix Jump (`van Emde Boas` / Binary Prefix-Skip) — *"Play 20 Questions to leap over identical beginnings"***
   If 1,000 keys share the first 30 identical bytes, don't march byte `0 → 1 → 2 → … → 30`. Check halfway, three-quarters, seven-eighths — landing on the first differing bit in $\log_2 w$ jumps.
4. **Cache-Optimal Radix Width (`11-11-10` vs `8-8-8-8` vs `16-16`) — *"Use the biggest cubby wall still within arm's reach"***
   Widening cubbies cuts passes (3 passes instead of 4 for `uint32_t`) right up until the cubby wall spills out of L1 cache / TLB and forces warehouse walks.

**Bottom line:** Cascade is asymptotically unbeatable when integers are **random, short ($w = O(\log N)$), and dense**. You beat it when keys are **wide** (Fusion / Prefix Jump), **structured or repetitive** (Entropy / Lambdaphone dispatch), or **sliced too narrowly for L1 cache** (Radix11).

---

## 2. From FFT / Wave Binning to Exact Binning to Cascade

### Why standard DFT/FFT on an array does not sort it
- Taking the 1D DFT of $A[0..N-1]$ maps **array-index rhythm** into frequency bins — it is bijective (invertible) on index order, not value order.
- Sorting by *value* requires projecting each value $A[i]$ onto its own frequency carrier:
  $$S(t) = \sum_{i=0}^{N-1} e^{2\pi i A[i] t / U}, \qquad \text{FFT}(S)[k] = \text{count of } k \text{ in } A$$
- [`fft_spectrometer_sort`](../benchmarks/binning_vs_neon_sort.cpp) proves this works **bit-exactly**, at $O(N \cdot U + U \log U)$ software cost (`0.68 ms` at $N=U=256$; `189.0 ms` at $N=U=4,096$).

### Exact Frequency Binning — $O(N + U)$, zero comparisons
- Dropping the trigonometric wave superposition leaves direct array accumulation (`bins[A[i]]++`) followed by a linear unpack scan.
- On Apple M1 Max (`U <= 65,536`):
  - `N = 256, U = 256` (20,000 warm runs): **`456 ns`** vs Backhaul Radix `974 ns` (**`2.1×` faster**).
  - `N = 1,000,000, U = 1,024`: **`0.38–0.43 ms`** (`~0.4 ns/item`, **`10.6×`** faster than LSD Radix, **`70×`** faster than `std::sort`).
  - `N = 1,000,000, U = 65,536`: **`1.32–1.34 ms`** (**`3.1×`** faster than LSD Radix, **`37×`** faster than `std::sort`).
- **Why you cannot "compress any universe to 256 bins in 1 pass and expand back":** By the pigeonhole principle, mapping $U > 256$ values into 256 counts discards which colliding values landed in each bin — lossy unless you preserve the remaining bits across multiple passes.

### Cascade as the exact algebraic continuation of Exact Binning
Represent every integer $x \in [0, U)$ in base $B$ with $d = \lceil \log_B U \rceil$ digits:
$$x = \sum_{k=0}^{d-1} x_k B^k, \qquad x_k \in [0, B)$$
- **Exact Binning** is simply the **$d = 1$ base case** ($B = U$): $\Theta(N + U)$.
- **Cascade (LSD / MSD Radix Sort)** iterates Exact Binning once per digit: $\Theta(d(N + B))$.
- With optimal radix $B = N$ on $w$-bit keys ($U = 2^w$):
  $$T_{\text{cascade}}(N, w) = \Theta\!\left(N \cdot \frac{w}{\log N}\right)$$

---

## 3. Silicon & Memory Physics (Apple M1 Max)

Verified via `sysctl` on the test machine:
- Cache line: **`128 B`** | VM page size: **`16 KB`**
- Performance-core L1d: **`128 KB`** (`1,024` cache lines) | L2: **`12 MB`**
- Efficiency-core L1d: **`64 KB`** | L2: **`4 MB`**
- Notable Fermat-prime / power-of-two milestones: $257 = 2^8 + 1$ (55th prime, $F_3$), $65,537 = 2^{16} + 1$ ($F_4$), and $2^{32} - 1 = 3 \times 5 \times 17 \times 257 \times 65537 = \prod_{i=0}^4 F_i$.

### Key hardware lessons
1. **Why L1 cannot be "virtually extended":** L1d is physically-tagged / VIPT SRAM wired ~4 cycles from the execution ports. Virtual memory maps pages (`16 KB`) in DRAM/TLB — it never increases L1 SRAM capacity.
2. **The Empty-Bin Unpack Wall (even with infinite L1):** Even on a hypothetical supercomputer with `16 GB` of L1d sorting `N = 1,000` 32-bit numbers, binning takes nanoseconds, **but unpacking still has to scan $U = 2^{32}$ empty bins (`~1 second`)** — slower than `std::sort` (`~20 µs`) by 50,000×! (For 64-bit keys, scanning $2^{64}$ bins takes centuries.) Avoiding empty-bin scans requires a sparse hierarchy (Cascade, van Emde Boas, or hash + sort).
3. **Why out-of-place LSD Radix (`4.4–6.1 ns/item`) beats in-place MSD American Flag + NEON (`14–24 ns/item`) at large $N$:** Out-of-place LSD writes sequentially into cache-line-aligned streams that saturate Apple Silicon memory bandwidth; in-place cycle-leader permutation chases random pointers across DRAM. In-place MSD+NEON still beats pure NEON (`1.6×–2.1×`) and `std::sort` (`2.9×–3.9×`) when zero `O(N)` extra heap is allowed.

---

## 4. Stress-Testing the Claim: "Is Cascade Mathematically As Good As We Can Do?"

### Where the claim SURVIVES (Unbreakable Core)
For **random-order, dense, fixed-width machine integers with $w = O(\log N)$** (polynomial universe $U = N^{O(1)}$, e.g. millions of `uint32_t` / `uint64_t` keys):
- $w / \log N = O(1)$, so Cascade runs in **$\Theta(N)$** — matching the trivial $\Omega(N)$ read-every-input lower bound.
- You cannot beat $\Theta(N)$ asymptotically here; you can only shave constant factors (`Radix11`, backhaul pipelining, SIMD leaves).

### Five Regimes That Break Cascade

| # | Regime | Cascade Cost | Algorithm That Beats It | Winning Bound / Real Speedup |
|---|---|---|---|---|
| **1** | **Wide Words** ($w \gg \log N$, Word RAM) | $\Theta(N \cdot w / \log N)$ (worse than $O(N \log N)$ once $w = \omega(\log^2 N)$) | **Han (2004)** deterministic; **Han–Thorup (2002)** randomized; **Andersson et al. (1998)** packed SWAR / Signature Sort ($w \ge \log^{2+\varepsilon} N$); **Fredman–Willard (1993)** Fusion Trees | $O(N \log\log N)$ det., $O(N \sqrt{\log\log N})$ rand., **$O(N)$** for $w \ge \log^{2+\varepsilon} N$. *(Whether $O(N)$ holds for all $w$ in $\log N \ll w \ll \log^2 N$ is a famous open problem!)* |
| **2** | **Structured / Low-Entropy Inputs** ($k$ runs or $K \ll N$ unique keys) | Always pays all $d$ passes (e.g. 6–8 passes for `u64`) | **Powersort / Timsort**, **`ViscousLaminar`**, **`MagneticSnap` (Hash-Collapse)** | $\Omega(N(1+H))$ adaptive; **`7.69×`** on `nearly_sorted`, **`13.57×`** vs `std::sort` (**`20.6×`** vs `Radix11`) on `few_unique_32` |
| **3** | **Adversarial Common Prefixes** (e.g. 256-bit keys sharing 31 leading bytes) | Top-Down MSD walks all $L$ shared bytes sequentially | **van Emde Boas / Binary Prefix-Skip** | $O(\log w)$ probes (`7` probes vs `32` byte-passes on 256-bit keys) |
| **4** | **Cache / External Memory I/O Wall** (Aggarwal & Vitter 1988) | 8-bit (`256` bins) does 4 passes on `u32`; naive 16-bit (`65K` bins) spills L1d & TLB | **Cache-tuned `11-11-10` Radix** (`2,048` bins = `8 KB` hist) / Multi-way Merge when $U \gg N$ | $\Omega\!\left(\frac{N}{B}\log_{M/B}\frac{N}{B}\right)$; `Radix11` (`17.64 ms`) beats `Radix8` (`23.39 ms`) by **`1.33×`** on `uniform_u64` (`25%` less DRAM traffic on `u32`) |
| **5** | **Non-Positional Orders** (custom comparators, computable reals) | Cannot run (no base-$B$ digit projection) | Comparison sorts (`std::sort`, NEON merge, `Powersort`) | $\Theta(N \log N)$ comparison lower bound is tight |

---

## 5. Worked Concrete Examples on `[1, 2, 3, 4]` and `[1, 4, 2, 3]`

### A. Fusion / SWAR — 4 comparisons in 1 single CPU subtraction
Pack sorted `[1, 2, 3, 4]` (4 bits each) into **one 20-bit integer** with a `1` guard bit in front of each lane:
```text
W_node = [1|0100] [1|0011] [1|0010] [1|0001]  = 0xa4e51   (keys: 4, 3, 2, 1)
```
Broadcast query `q = 3` (`0011`) with `0` guard bits and run **one CPU subtraction**:
```text
  W_node = [1|0100] [1|0011] [1|0010] [1|0001]   (0xa4e51)
- W_q    = [0|0011] [0|0011] [0|0011] [0|0011]   (0x18c63)
---------------------------------------------------------
  diff   = [1|0001] [1|0000] [0|1111] [0|1110]   (0x8c1ee)
            ^        ^        ^        ^
  guards =  1        1        0        0   -> two 0s => rank(3) = 2 in O(1)!
```
- Any lane where `key < q` borrows from its guard bit (`1 → 0`); any lane where `key >= q` keeps `1`.
- For wide 64-bit padded keys `0xAAAAAAAAAAAA000{1,4,2,3}`, XORing isolates the **3 distinguishing bits** (`bits 0..2`) out of 64 — one multiply-mask compresses 64 bits directly into `[001, 100, 010, 011]` without Cascade's 8 byte passes.

### B. Entropy / Runs (`Powersort` & `Hash-Collapse`)
- On `[1, 2, 3, 4]`: detects `1` monotonic run → **done in 1 scan, 0 writes**.
- On `[1, 4, 2, 3]`: detects `2` runs (`[1, 4]` and `[2, 3]`) → **1 scan + 1 linear merge**.
- On `10M` copies of `{1, 4, 2, 3}` (even 64-bit): tallies into a `4`-slot hash table in **1 pass**, sorts `4` keys, unpacks.

### C. Prefix Jump (`van Emde Boas`)
- On 256-bit keys `0xAA…AA0{1,4,2,3}` sharing 31 leading bytes (diverging at bit `253`):
  - Top-Down MSD Cascade walks bytes `0, 1, …, 31` (**`32` passes**).
  - Binary Prefix-Skip probes `128 → 192 → 224 → 240 → 248 → 252 → 253` (**`7` probes** = $\log_2 256$).

### D. Radix Width (`1-bit` vs `3-bit` — toy twin of `8-bit` vs `11-bit`)
- `[1, 4, 2, 3]` in binary is `[001, 100, 010, 011]` (3 bits):
  - **1-bit Cascade (`2` bins):** 3 passes (`[4,2|1,3]` → `[4,1|2,3]` → `[1,2,3|4]`).
  - **3-bit Cascade (`8` bins):** widens bins to cover all 3 bits → collapses 3 passes into **1 pass** (= Exact Binning).

---

## 6. Bonus Connection to Prism (`Blind Mode` & `Name-vs-Prime Phase Delta`)

Running [Prism](https://prismhz.dev) spectroscopy on [`exact_binning_sort`](../benchmarks/binning_vs_neon_sort.cpp) vs [`cascaded_binning_radix_backhaul`](../benchmarks/binning_vs_neon_sort.cpp) revealed an unexpected insight about code compression itself:

| Kernel | Code-Only Body (`zlib -9` floor) | Prism `addr` (flat → grouped) | 1-Letter Fn (`a`/`b`) | Blind Address-Only |
|---|---:|---:|---:|---:|
| `exact_binning_sort` | `91` tok (`196 B`) | `12 → 10` tok | `6` tok | **`5` tok** (`[MODEL:addr] L1-L12`) |
| `cascaded_binning_radix_backhaul` | `260` tok (`433 B`) | `16 → 14` tok | `6` tok | **`5` tok** (`[MODEL:addr] L1-L33`) |

- **In `addr` mode**, 100% of the `12` vs `16` difference was English identifier length — once stripped to addresses, both collapse to the exact same **`5`-token** `O(1)` pointer floor.
- **In the body**, even after stripping every identifier to 1 letter or nothing, the irreducible structural ratio remains **`2.27×`** (`373 B` vs `164 B` zlib floor), matching the real single-pass M1 Max runtime ratio (`456 ns` vs `974 ns` = `2.1×`).
- That directly led to three Prism features shipped on `main`: default file-header path grouping (`## path` + `::symbol`), **Blind / Address-Only Mode** (`prism skeleton --blind`), and **Name-vs-Prime Phase Delta** (`prism phase-delta`).
