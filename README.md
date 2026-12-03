# Apple Silicon Matrix Multiplication (ARM NEON + Cache Blocking)

A high-performance C++ demonstration comparing a naive $O(N^3)$ matrix multiplication algorithm against an optimized version tailored specifically for **Apple Silicon (M1/M2/M3/M4)** architectures. 

The optimized implementation leverages **Cache Blocking (Loop Tiling)** and **ARM NEON SIMD intrinsics** to maximize memory bandwidth and instruction-level parallelism.

---

## 🚀 Key Features & Optimizations

1. **Naive Baseline (`matrixMultiplyNaive`)**: 
   - Standard triple-nested loop implementation ($O(N^3)$).
   - Suffers from poor spatial locality and frequent cache misses due to strided memory access on matrix $B$.

2. **Optimized Implementation (`matrixMultiplyOptimized`)**:
   - **Cache Blocking (Loop Tiling)**: Partitions matrices into $64 \times 64$ blocks (`BLOCK_SIZE = 64`) so sub-matrices fit comfortably within the CPU's L1/L2 caches, drastically reducing main memory accesses.
   - **Loop Reordering (`i-k-j`)**: Ensures contiguous, sequential memory access across rows.
   - **ARM NEON SIMD Vectorization**: Utilizes `<arm_neon.h>` intrinsics (`vdupq_n_f32`, `vld1q_f32`, `vst1q_f32`) to process 4 single-precision floats (`float32x4_t`) simultaneously per CPU cycle.
   - **Fused Multiply-Add (FMA)**: Uses `vmlaq_f32` to perform multiplication and addition in a single hardware instruction, improving both throughput and floating-point precision.

3. **Built-in Benchmarking & Verification**:
   - Generates deterministic random $512 \times 512$ matrices.
   - Measures execution time in milliseconds using `std::chrono::high_resolution_clock`.
   - Automatically verifies numerical accuracy between the naive and optimized outputs.

---

## 🛠️ Prerequisites

* **Hardware**: Mac with Apple Silicon (M1, M2, M3, or M4 series) or any ARM64-based processor supporting NEON.
* **Compiler**: `clang++` (via Xcode Command Line Tools) or `g++` supporting C++11 or later.

---

## 💻 Compilation & Usage

To get accurate benchmark results, make sure to compile with optimization flags enabled (`-O3`). 

1. **Clone the repository:**
   ```bash
   git clone https://github.com/yourusername/your-repo-name.git
   cd your-repo-name
   ```

2. **Compile the code:**
   ```bash
   clang++ -O3 -std=c++17 matrix_multiplication.cpp -o matrix_bench
   ```
   *(Note: On Apple Silicon, Clang targets ARM64 and enables NEON automatically.)*

3. **Run the benchmark:**
   ```bash
   ./matrix_bench
   ```

---

## 📊 Example Output

Running the benchmark on an Apple Silicon Mac produces output similar to the following:

```text
Running Benchmark on Apple Silicon with Matrix Size: 512x512

Naive Implementation Time:    142.35 ms
Optimized Implementation Time: 3.12 ms

Speedup: 45.62x faster
Verification: PASSED
```
*(Actual execution times will vary depending on your specific chip generation and thermal state.)*

---

## 📂 Repository Structure

```text
.
├── matrix_multiplication.cpp   # Complete source code (Naive, Optimized, and Benchmark harness)
└── README.md                   # Project documentation
```

---

## 🔮 Future Improvements

- [ ] Add multi-threading using Grand Central Dispatch (GCD) or OpenMP to utilize all performance cores.
- [ ] Explore Apple's Accelerate framework (`cblas_sgemm`) / AMX co-processor as a theoretical upper-bound comparison.
- [ ] Support arbitrary non-square matrix dimensions ($M \times K$ and $K \times N$).
