# RCRE Algorithm Catalog — Implemented & Target Roadmap

RCRE maintains two living inventories of algorithms as the engine evolves:

1. **[Implemented Algorithms Catalog](#-implemented-algorithms-catalog)** — every algorithm currently built, tested, and verified across the core ISO C23 library (`src/`) and turnkey applications (`projects/`).
2. **[Target Algorithms to Implement (Next Phase)](#-target-algorithms-to-implement-next-phase)** — the dedicated roadmap list for the next phase of algorithms targeted for implementation.

## Quick Navigation

- [1. Core Systems, Memory, Concurrency & Networking](#1-core-systems-memory-concurrency--networking)
- [2. Dense & Sparse Linear Algebra, BLAS/HAL & Special Functions](#2-dense--sparse-linear-algebra-blashal--special-functions)
- [3. Direct Matrix Factorizations & Eigensolvers](#3-direct-matrix-factorizations--eigensolvers)
- [4. Iterative Krylov Solvers & Geometric Multigrid](#4-iterative-krylov-solvers--geometric-multigrid)
- [5. FFT & Spectral Methods](#5-fft--spectral-methods)
- [6. PDE & Physics Simulation](#6-pde--physics-simulation)
- [7. Numerical Optimization](#7-numerical-optimization)
- [8. Random Number Generation, Quasi-Monte Carlo & MCMC](#8-random-number-generation-quasi-monte-carlo--mcmc)
- [9. Statistics, Streaming Analytics & Evaluation Metrics](#9-statistics-streaming-analytics--evaluation-metrics)
- [10. DataFrames, Compression & Scientific I/O](#10-dataframes-compression--scientific-io)
- [11. Safe Strings & Natural Language Processing (NLP)](#11-safe-strings--natural-language-processing-nlp)
- [12. Computer Vision, Image Processing & Codecs](#12-computer-vision-image-processing--codecs)
- [13. Classical Machine Learning, Preprocessing & Vector Search](#13-classical-machine-learning-preprocessing--vector-search)
- [14. Autograd & Deep Learning Primitives](#14-autograd--deep-learning-primitives)
- [15. Transformers & LLM Inference / Training](#15-transformers--llm-inference--training)
- [16. Generative Models, Diffusion & FLUX.1-schnell](#16-generative-models-diffusion--flux1-schnell)
- [17. Distributed (MPI) & GPU Compute (CUDA / Metal)](#17-distributed-mpi--gpu-compute-cuda--metal)
- [18. 2D Image Reconstruction Engine (`src/recon/`)](#18-2d-image-reconstruction-engine-srcrecon)
- [19. Project-Specific Algorithms (`projects/`)](#19-project-specific-algorithms-projects)
- [Target Algorithms to Implement (Next Phase)](#-target-algorithms-to-implement-next-phase)

---

## ✅ Implemented Algorithms Catalog

### 1. Core Systems, Memory, Concurrency & Networking
| Algorithm / Mechanism | Method & Key Details | Source |
| :--- | :--- | :--- |
| **Linear Bump Arena Allocator** | Power-of-two aligned bump allocation, caller-backed freestanding buffers, $\mathcal{O}(1)$ bulk reset & temp checkpoints, dual-arena graph context | `src/core/arena.c` |
| **Strided N-D Tensor Views & Broadcasting** | Rank 1–8 zero-copy `slice`, `reshape`, `permute`, `transpose`, 0-stride NPY broadcasting (`add`/`mul`) | `src/core/tensor.c` |
| **Deterministic Input Adaptation** | Aspect-preserving letterboxing, HWC $\leftrightarrow$ CHW layout conversion, dtype cast, per-channel normalization | `src/core/adapt.c` |
| **Lock-Free Atomic Work-Stealing ThreadPool** | Cache-line-padded atomic fetch-and-add 1D (`parallel_for`, indexed) & 2D spatial tile scheduler, nested-call serial guard, OS QoS / P-E core steering | `src/core/threadpool.c` |
| **Lock-Free SPSC Frame Ring Buffer** | `<stdatomic.h>` triple-buffer circular queue with drop-oldest latest-frame semantics | `src/extras/rcre_ringbuf.c` |
| **CPU Topology & Cache Hierarchy Probe** | Runtime CPUID / `sysctl` / Linux `sysfs` ISA + L1D/L2/L3 probing, P/E core counts, cgroup v2 CPU quota, memory pressure | `src/hal/cpu_probe.c` |
| **Hardware-Cycle Profiling & Telemetry** | ARM64 `cntvct_el0` / x86 `RDTSC` scoped zone ring buffer, Perfetto/Chrome Trace JSON & standalone HTML export | `src/core/prof.c` |
| **Shared-Nothing HTTP/1.1 Event Reactor** | Per-core `kqueue`/`epoll` event loop, zero-copy `RCRE_Slice` HTTP/1.1 parser, slab-pooled I/O buffers, per-worker arena rewind | `src/extras/http_server.c` |

### 2. Dense & Sparse Linear Algebra, BLAS/HAL & Special Functions
| Algorithm / Mechanism | Method & Key Details | Source |
| :--- | :--- | :--- |
| **BLIS 5-Loop Packed GEMM (`F32`/`F64`/`I8`/`BF16`)** | Zero-malloc panel packing, `transA`/`transB`, cache-derived blocking + offline autotuner presets; NEON (`8×12`, `6×8`, SDOT/I8MM `8×8`, BFMMLA `8×8`), AVX2 (`6×16`, `6×8`, `4×16`), AVX-512 (`12×32`, `8×16`, DPBF16 `8×32`), WASM SIMD128 (`4×8`), scalar | `src/hal/gemm_blis.h`, `src/hal/gemm_presets.h`, `src/hal/kernels_*.c` |
| **Multi-Threaded Aspect-Aware SGEMM & Blocked DGEMM** | Row/column aspect-aware slab parallelism (`rcre_hal_gemm_f32_mt`) & deterministic A-panel blocked DGEMM | `src/hal/hal_dispatch.c`, `src/core/linalg.c` |
| **SIMD BLAS-1 & BLAS-2 (`F32`/`F64`/`I8`)** | Dispatched `dot`, `axpy`, `gemv`, `scale`, `sum` across NEON, AVX2, AVX-512, WASM SIMD128, and scalar | `src/hal/hal_dispatch.c`, `src/hal/kernels_*.c`, `src/core/linalg.c` |
| **1.58-bit Ternary SIMD Kernels (`I2_S` & `TL1` LUT)** | 4-way interleaved 128-weight `I2_S` (`dot_i2_i8` via NEON `vdotq_s32` / AVX2) & multiply-free 16-row tiled `TL1` LUT (`gemv_tl1_i8` via `vqtbl1q_u8` / `pshufb` / `i8x16.swizzle`) | `src/hal/kernels_*.c`, `src/hal/hal_dispatch.c` |
| **Triangular Solvers (`trsm`, `trsv`)** | Row-major dense F64 multi-RHS and single-vector triangular solves (upper/lower, transpose, unit/non-unit) | `src/core/linalg.c` |
| **Compensated & Pairwise Reductions** | Kahan–Neumaier 2-accumulator sum & dot (`F64`/`F32`, $\le 2$ ULP bound) and recursive pairwise split sum | `src/core/reduce.c` |
| **CSR & 4×4 Block-CSR (`BCSR4`) Sparse Engine** | Dense $\leftrightarrow$ CSR/BCSR4 conversion, CSR & SIMD `BCSR4` SpMV, scalar magnitude & 4×4 block Frobenius pruning, `.rbcsr` I/O | `src/core/sparse.c` |
| **Special Mathematical Functions** | `erf`/`erfc` (power series + DLMF 8.9.8 modified Lentz CF), `lgamma` (Lanczos + reflection), `digamma` (recurrence + Bernoulli series), `logsumexp`, `expit`, tail-accurate `norm_cdf` | `src/core/sf.c` |

### 3. Direct Matrix Factorizations & Eigensolvers
| Algorithm / Mechanism | Method & Key Details | Source |
| :--- | :--- | :--- |
| **LU Factorization & Solve (`dgetrf`/`dgetrs`-class)** | In-place row-major $PA = LU$ with partial pivoting and multi-RHS forward/backward solve | `src/core/direct.c` |
| **Cholesky Factorization & Solve (`dpotrf`/`dpotrs`-class)** | In-place lower $L$ or upper $L^T$ SPD factorization and multi-RHS solve | `src/core/direct.c` |
| **Householder QR & Least-Squares (`dgeqrf`-class)** | Scaled Householder reflectors $I - \tau v v^T$, explicit $Q$ reconstruction, and $\min \|Ax - b\|_2$ multi-RHS solve | `src/core/direct.c` |
| **Symmetric Eigensystem (`dsyev`-class)** | Householder tridiagonalization + Wilkinson-shift implicit QL iteration with optional eigenvector accumulation | `src/core/direct.c` |

### 4. Iterative Krylov Solvers & Geometric Multigrid
| Algorithm / Mechanism | Method & Key Details | Source |
| :--- | :--- | :--- |
| **Sparse Preconditioners (`F64`/`F32`)** | Jacobi, Weighted Jacobi, and zero-fill Incomplete LU (`ILU(0)`) factorization + triangular solve | `src/core/krylov.c` |
| **PCG & Flexible CG (FCG)** | Preconditioned Conjugate Gradient & Flexible-CG for SPD sparse systems | `src/core/krylov.c` |
| **BiCGStab** | Preconditioned Bi-Conjugate Gradient Stabilized solver for non-symmetric sparse systems | `src/core/krylov.c` |
| **Restarted GMRES($m$)** | Arnoldi iteration with Modified Gram–Schmidt re-orthogonalization and Householder QR Hessenberg solve | `src/core/krylov.c` |
| **2D Geometric Multigrid (V-Cycle & FAS)** | Red-Black Gauss–Seidel smoothers, full-weighting restriction, bilinear prolongation, exact dense coarse solve (`F64`/`F32`) | `src/core/multigrid.c` |

### 5. FFT & Spectral Methods
| Algorithm / Mechanism | Method & Key Details | Source |
| :--- | :--- | :--- |
| **General-Size 1D F64 FFT** | Mixed-radix Cooley–Tukey (factors 2, 3, 5, 7) + Bluestein Chirp-Z algorithm for arbitrary prime/composite lengths | `src/core/fft.c` |
| **In-Place Power-of-2 F64 FFT** | Iterative radix-2 decimation-in-time (DIT) with precomputed per-call twiddle table | `src/core/fft.c` |
| **1D/2D F32 FFT & Frequency Filtering** | Radix-2 Cooley–Tukey 1D/2D FFT/IFFT, `fftshift_2d`/`ifftshift_2d`, Ideal & Gaussian low-pass/high-pass spectral filters | `src/cv/fft.c` |

### 6. PDE & Physics Simulation
| Algorithm / Mechanism | Method & Key Details | Source |
| :--- | :--- | :--- |
| **2D 5-Point & 3D 7-Point Laplacian Stencils** | Slab-parallel structured-grid Dirichlet Laplacian operators (`F64`/`F32`) | `src/core/pde.c`, `src/core/pde3d.c` |
| **2D & 3D Spectral Poisson Solvers (DST-I)** | Separable Discrete Sine Transform (Type I via F64 FFT) + eigenvalue division; auto-switching 2D Spectral/Multigrid driver | `src/core/pde.c`, `src/core/pde3d.c` |
| **2D Heat Equation (FTCS)** | Explicit Forward-Time Central-Space step with strict CFL stability gating | `src/core/pde.c` |
| **1D Burgers Conservation Law (MUSCL-Upwind)** | 2nd-order TVD minmod slope limiter + Roe-split upwind flux, Shu–Osher initial data, exact Hopf–Lax oracle | `src/core/pde.c` |
| **1D Symplectic Wave Equation (DDK Leapfrog)** | Drift-Drift-Kick leapfrog integrator with CFL check and discrete energy diagnostic | `src/core/pde.c` |
| **2D Barnes–Hut $N$-Body & Velocity-Verlet** | Deterministic recursive quadtree with center-of-mass aggregation, Plummer softening, slab-parallel forces, symplectic Verlet | `src/core/nbody.c` |

### 7. Numerical Optimization
| Algorithm / Mechanism | Method & Key Details | Source |
| :--- | :--- | :--- |
| **L-BFGS** | Nocedal–Wright two-loop recursion, Armijo backtracking line search, `ftol`/`gtol`/`xtol` stopping, optional box bounds | `src/core/opt.c` |
| **FISTA** | Beck–Teboulle Fast Iterative Shrinkage-Thresholding with proximal operator & adaptive backtracking Lipschitz estimate | `src/core/opt.c` |
| **Cyclic Coordinate Descent (LASSO)** | Exact soft-thresholding coordinate updates with $A^T A$ Gram bookkeeping | `src/core/opt.c` |
| **SPSA (Zeroth-Order Optimization)** | Spall's 2-point and 4-point Simultaneous Perturbation Stochastic Approximation driven by PCG64 | `src/core/opt.c` |

### 8. Random Number Generation, Quasi-Monte Carlo & MCMC
| Algorithm / Mechanism | Method & Key Details | Source |
| :--- | :--- | :--- |
| **PCG64 (`PCG-XSL-RR-128/64`)** | NPY bit-exact 128-bit LCG, SplitMix64 seeding, deterministic worker substreams, $\mathcal{O}(\mathrm{popcount}(n))$ skip-ahead | `src/core/rng.c`, `src/core/rng_pcg_table.h` |
| **Philox-4x32-10 Counter RNG** | cuRAND bit-compatible 10-round counter-based PRNG (CPU & CUDA bit-identical) | `src/core/rng.c` |
| **Sobol' ($d=1..20$) & Halton ($d=1..3$) QMC** | Stateless Joe–Kuo direction-number Sobol' (canonical Joe–Kuo unscrambled) and prime-base radical-inverse Halton sequences | `src/core/rng.c`, `src/core/rng_sobol_table.h` |
| **Metropolis–Hastings (MH)** | Symmetric Gaussian random-walk MCMC chain | `src/core/mcmc.c` |
| **Hamiltonian Monte Carlo (HMC)** | Symplectic leapfrog trajectory sampler with exact Metropolis/slice acceptance | `src/core/mcmc.c` |
| **No-U-Turn Sampler (NUTS)** | Hoffman–Gelman recursive binary leapfrog tree, U-turn check, slice sampling, dual-averaging step-size adaptation, divergence guard | `src/core/mcmc.c` |
| **Effective Sample Size (ESS)** | Geyer's initial monotone sequence autocorrelation estimator | `src/core/mcmc.c` |
| **Multi-Method Box Integrator** | Plain MC, Antithetic Variates, Stratified grid, Sobol' QMC, and Halton QMC numerical integration | `src/core/mcmc.c` |

### 9. Statistics, Streaming Analytics & Evaluation Metrics
| Algorithm / Mechanism | Method & Key Details | Source |
| :--- | :--- | :--- |
| **Welford Online Moments & Chan Parallel Merge** | Single-pass mean, variance, skewness, excess kurtosis, and associative parallel merge | `src/core/stream.c`, `src/ml/stat.c` |
| **$\text{P}^2$ Streaming Quantile Estimator** | Jain–Chlamtac 5-marker parabolic/piecewise-linear $\mathcal{O}(1)$-memory online quantile estimation | `src/core/stream.c` |
| **Ordinary & Moving-Block Bootstrap** | PCG64 substream-parallelizable resampling with wraparound moving blocks | `src/core/stream.c` |
| **Quickselect Exact Quantiles & Correlations** | $\mathcal{O}(N)$ Hoare quickselect percentiles/IQR; sample covariance, Pearson, and tied-rank Spearman matrices | `src/ml/stat.c` |
| **ML Evaluation Metrics & K-Fold CV** | ROC-AUC, PR-AUC, Confusion Matrix, F1, MCC, Log-Loss, MSE/RMSE/MAE/$R^2$, Silhouette, Davies–Bouldin, K-Fold & Stratified K-Fold | `src/ml/metric.c` |

### 10. DataFrames, Compression & Scientific I/O
| Algorithm / Mechanism | Method & Key Details | Source |
| :--- | :--- | :--- |
| **Columnar DataFrame, LSD Radix Sort & GroupBy** | Arrow-compatible columns with null bitmaps, 4-pass 8-bit LSD radix sort ($\mathcal{O}(N)$), hash GroupBy, morsel-driven parallel out-of-core CSV GroupBy | `src/core/df.c` |
| **Zarr v3 Chunked N-D Arrays** | POSIX file-store 1–8D chunked I/O, binary16 conversion, slab-parallel block I/O, deterministic Neumaier `reduce_sum`, `bytes` & opt-in `zstd` codecs | `src/core/chunked.c`, `src/core/zarr_zstd.c` |
| **Fast Float Parsing & SIMD Parallel CSV** | Clinger / Eisel–Lemire 0-ULP float32 parser + `mmap` SIMD slab-parallel CSV/TSV reader | `src/core/io.c` |
| **Byte-Shuffle + LZ4-Class Block Codec (`RCRZ`)** | SIMD 16/32-bit byte-shuffle/unshuffle + zero-dependency lossless LZ4-class block compression | `src/core/io.c` |
| **Zero-Copy Containers & ABI Bridges** | `.npy` v1/v2, `.safetensors` (with SIMD F16/BF16 dequant), ping-pong async `.npy` stream, DLPack v1.0 & Apache Arrow C Data Interface | `src/core/io.c` |

### 11. Safe Strings & Natural Language Processing (NLP)
| Algorithm / Mechanism | Method & Key Details | Source |
| :--- | :--- | :--- |
| **SIMD UTF-8 Validation & String Scanners** | Keiser–Lemire 3-table vectorized RFC 3629 UTF-8 validation, SIMD `find_substr`, byte find/count, ASCII case folding | `src/core/str.c`, `src/core/slice.c`, `src/hal/kernels_*.c` |
| **Arena String Interning Pool (`RCRE_StrPool`)** | Seeded 64-bit hash + power-of-two open-addressed zero-malloc interning table | `src/core/str.c` |
| **Pull Tokenizers, N-Grams & Sentence Splitter** | Zero-copy word, character n-gram, word n-gram ring-buffer, and sentence iterators | `src/core/nlp.c` |
| **Okapi BM25 Inverted Index & RRF Fusion** | Two-pass CSR posting-list index, reusable $\mathcal{O}(\text{touched})$ scratch + min-heap top-$k$, multi-list Reciprocal Rank Fusion | `src/core/nlp.c` |
| **TF-IDF Vectorizer & Signed Feature Hashing** | standard smooth/sublinear TF-IDF $\to$ `RCRE_CSRMatrix`, Weinberger signed hashing, sparse CSR cosine similarity | `src/core/nlp.c` |
| **Aho–Corasick Flat-Table DFA** | 256-transition 1-load/byte multi-pattern automaton with streaming scan and single-pass redactor | `src/core/nlp.c` |
| **Fuzzy String Similarity Metrics** | Myers 64-bit bit-parallel Levenshtein (+ 2-row DP fallback), Jaro–Winkler, and n-gram Jaccard | `src/core/nlp.c` |
| **Dataset Deduplication & RAG Chunking** | 64-bit Charikar SimHash + popcount Hamming, $K$-permutation MinHash, UTF-8 word-boundary sliding-window chunker | `src/core/nlp.c` |
| **Topic Modeling (Sparse HALS NMF & Gibbs LDA)** | Sparse CSR Hierarchical ALS NMF ($\mathcal{O}(K\cdot\text{nnz})$) and PCG64 Collapsed Gibbs Sampling LDA | `src/core/nlp.c` |
| **Native Sparse Text Classifiers** | Single-pass Multinomial & Complement Naive Bayes and L2-regularized Multi-Class Softmax Sparse SGD | `src/core/nlp.c` |
| **Graph Summarization & Keyword Extraction** | LexRank/TextRank PageRank power iteration + Maximal Marginal Relevance (MMR) summarization; co-occurrence TextRank keywords | `src/core/nlp.c` |

### 12. Computer Vision, Image Processing & Codecs
| Algorithm / Mechanism | Method & Key Details | Source |
| :--- | :--- | :--- |
| **Color Conversions** | SIMD 15-bit fixed-point Rec.601 RGB $\to$ Gray (0-LSB Rec.601 exact), RGB $\leftrightarrow$ BGR, RGB $\leftrightarrow$ HSV | `src/cv/color.c`, `src/hal/kernels_*.c` |
| **Spatial Filtering & Convolution** | Separable 2D Gaussian blur, 3×3 Sobel gradients, general 2D convolution, Box/Sharpen/Emboss/High-Pass kernels | `src/cv/filter.c` |
| **Continuous Resampling (16 GM Kernels)** | Nearest/Bilinear subpixel resize + windowed continuous separable resampler (Point, Box, Triangle, Hermite, Hanning, Hamming, Blackman, Gaussian, Quadratic, Cubic, Catmull-Rom, Mitchell, Lanczos, Bessel $J_1$, Sinc) | `src/cv/geom.c`, `src/cv/resize_windowed.c` |
| **Bounded Strip-Streaming CV DAG Pipeline** | Automatic cumulative halo computation & per-strip tiled parallel execution across 32 stages (color, blur, sharpen, Sobel, morphology, custom) | `src/cv/strip_pipeline.c` |
| **Feature Detection & Binary Descriptors** | Harris corners + patch matching (Lowe's ratio); FAST-9 corners + intensity-centroid orientation + 256-bit rotated BRIEF (**ORB**) + Hamming matching | `src/cv/features.c` |
| **Homography, RANSAC & Panorama Stitching** | 8-DOF DLT (Gauss–Jordan partial pivoting), RANSAC inlier consensus, projective bilinear warp, cylindrical projection, 2-image stitcher | `src/cv/homography.c` |
| **Integral Images & Lucas–Kanade Optical Flow** | 2D Summed-Area Table (SAT), $\mathcal{O}(1)$ box filter, and dense/strided Lucas–Kanade velocity field | `src/cv/optical_flow.c` |
| **Zero-Dependency Image Codecs** | PPM (P6), BMP (24-bit), PNG (built-in zlib/DEFLATE Huffman, Paeth/Sub/Up/Avg filters, CRC32/Adler-32), baseline JPEG (8×8 DCT, Huffman, YCbCr) | `src/cv/codec.c` |
| **CNN Primitives & ONNX U-Net Runtime** | Conv2D (strip-chunked `im2col` + BLIS GEMM), Depthwise/Pointwise Conv2D, BatchNorm2D + Conv-BN folding, ReLU6, GAP, Softmax; zero-dep ONNX Protobuf graph executor (`Conv`, `ConvTranspose`, `MaxPool`/`AveragePool`, `Resize`, `Concat`, `GroupNorm`, `BatchNorm`, `InstanceNorm`, `Slice`, `Pad`, `SiLU`/`LeakyReLU`/`Sigmoid`/`Tanh`, `Add`/`Sub`/`Mul`/`Div`, `Clip`, F16/I64) | `src/cv/nn.c`, `src/cv/onnx_subset.c` |

### 13. Classical Machine Learning, Preprocessing & Vector Search
| Algorithm / Mechanism | Method & Key Details | Source |
| :--- | :--- | :--- |
| **Linear Models** | OLS (normal equations w/ partial pivoting), Logistic Regression (GD), Pegasos Linear SVM, ElasticNet L1+L2 Coordinate Descent | `src/ml/linear.c` |
| **Clustering (`k`-Means, `e`-Means, DBSCAN)** | Lloyd $k$-Means w/ $k$-Means++ ($D^2$) & multi-start; **e-Means** mini-batch EMA + scaling-law recipe + Gumbel-max revival; DBSCAN $\epsilon$-density clustering | `src/ml/cluster.c`, `src/ml/e_means.c` |
| **Principal Component Analysis (PCA)** | Covariance power iteration with Hotelling deflation (`svd_flip` sign convention), transform & inverse reconstruction | `src/ml/cluster.c`, `src/ml/stat.c` |
| **Tree Ensembles (Random Forest & GBDT)** | Bootstrap bagged Random Forest classifier (quantile-probe Gini splits); zero-alloc flat-array GBDT ensemble predictor | `src/ml/forest.c`, `src/ml/gbdt_infer.c` |
| **Feature Preprocessing & Imputation** | `StandardScaler`, `MinMaxScaler`, `RobustScaler` (median/IQR), `SimpleImputer`, `OneHotEncoder`, train/test split & shuffling batch iterator | `src/ml/prep.c`, `src/nn/data.c` |
| **HNSW Approximate Nearest-Neighbor Search** | Multi-layer Hierarchical Navigable Small World graph in `RCRE_Arena` (L2 & Cosine metrics w/ SIMD dot) | `src/ml/hnsw.c` |

### 14. Autograd & Deep Learning Primitives
| Algorithm / Mechanism | Method & Key Details | Source |
| :--- | :--- | :--- |
| **Scalar Reverse-Mode Autograd DAG** | `micrograd`-style scalar nodes, explicit-stack iterative topological sort (cycle-checked), Graphviz export | `src/autograd/scalar_autograd.c` |
| **Dynamic Tensor Tape VJP Autograd** | 35+ differentiable ops (`matmul`, strip-chunked `im2col`/`col2im` BLIS-GEMM `conv2d` & `conv_transpose2d`, `maxpool2d`, `upsample2d_bilinear`, `center_crop_4d`, `pad_4d`, `attention`, `mhsa`, `layernorm`, `groupnorm`, `film`, `adaln`, `patchify`/`unpatchify`, `reparameterize`, activations), optional MT/GPU exec ctx & Xavier/He init | `src/autograd/tensor_autograd.c` |
| **General-Purpose Production U-Net (`RCRE_UNet`)** | Depth 2–5 configurable encoder–decoder (MaxPool/AvgPool/Strided, Bilinear/Nearest/ConvTranspose, GroupNorm/None/BN-infer, ReLU/SiLU/LeakyReLU, residual & global-residual modes), zero-grad ping-pong & overlap-tiled inference, stage-checkpointed training, multi-schema `.safetensors` (Native / Standard NCHW / Diffusers / Custom, F32/F16/BF16) & ONNX Protobuf export | `src/nn/unet.c`, `include/rcre_unet.h` |
| **Losses, Metrics & Deep Learning Optimizers** | MSE, BCE, BCE-with-Logits, Cross-Entropy, Spatial CE, Soft Dice (binary/multi-class), L1, Charbonnier, $\beta$-VAE KL, IoU/Dice eval; **SGD w/ Momentum**, **Decoupled AdamW**, **Lion**, factored **Adafactor**, global $L_2$ grad-norm clipping | `src/nn/loss.c`, `src/nn/optim.c` |

### 15. Transformers & LLM Inference / Training
| Algorithm / Mechanism | Method & Key Details | Source |
| :--- | :--- | :--- |
| **Pre-LayerNorm GPT (Train & Infer)** | Analytical forward/backward kernels, causal MHSA, cosine-warmup AdamW, SafeTensors weight binding, batched prefill + single-token decode | `src/transformer/nn.c`, `model.c`, `optim.c`, `generate.c` |
| **Multi-Precision SIMD KV-Cache** | `F32`, `F16`, and per-slot quantized `Q8` KV-cache (`2.0×`/`3.8×` memory reduction) | `src/transformer/kv_cache.c` |
| **LLaMA Architecture & Flash-Attention GQA** | `RMSNorm`, **RoPE**, **SwiGLU**, tiled online-softmax **Flash-Attention GQA** ($\mathcal{O}(1)$ score memory), LoRA fine-tuning, BF16 activation checkpointing | `src/transformer/llm.c` |
| **Block-32 Quantization & GGUF v2/v3** | `Q8_0`/`Q4_0` block-32 quantize/dequantize, fused SIMD quantized dot/GEMV, zero-copy GGUF v2/v3 reader & writer | `src/transformer/llm.c`, `gguf.c` |
| **BitNet b1.58 (`W1.58A8`, SubLN, ReLU², NeoX RoPE & STE QAT)** | Per-token dynamic `int8` absmax activation quantization, `I2_S` & 16-row tiled `TL1` packers, SubLN (`rms_attn_sub`/`rms_ffn_sub`), Squared-ReLU GLU, NeoX `rotate_half` RoPE, fast NEON `Q8_0×Q8_0` SDOT `lm_head`, GGUF `TQ1_0`/`TQ2_0`/`I2_S`, and Straight-Through Estimator QAT | `src/transformer/bitnet.c`, `src/transformer/llm.c`, `src/transformer/gguf.c` |
| **Tokenizers & Sampling** | Character, subword BPE, and hash-indexed `RCRE_ByteBPE`; Temperature, Top-K, Top-P (nucleus), **Min-P**, and windowed Repetition Penalty sampler | `src/transformer/tokenizer.c`, `llm.c`, `generate.c` |

### 16. Generative Models, Diffusion & FLUX.1-schnell
| Algorithm / Mechanism | Method & Key Details | Source |
| :--- | :--- | :--- |
| **ConvAE, $\beta$-VAE & Spatial Latent VAE** | Convolutional/denoising AE, reparameterized ELBO $\beta$-VAE, latent interpolation, PSNR telemetry | `src/gen/ae.c`, `src/gen/vae.c` |
| **DDPM / DDIM Diffusion & Tiny U-Net** | Linear & Cosine $\beta$-schedules, GroupNorm+FiLM residual Tiny U-Net, ancestral DDPM & $\eta$-DDIM samplers | `src/gen/diffusion.c` |
| **ViT, DiT & Text-Conditioned Rectified Flow** | Vision Transformer, AdaLN-Zero DiT, Text-DiT with Classifier-Free Guidance (CFG) for DDIM & Rectified Flow Euler ODE | `src/gen/vit_dit.c`, `src/gen/text_dit.c` |
| **Model Lifecycle (Prune / Compress / Quantize)** | Magnitude pruning, 0-ULP byte-shuffled RCRZ (`.rgc1`), post-training `F16`/`BF16`/`Q8_0`/`Q4_0` quantization (`.rgq1`) w/ SQNR | `src/gen/lifecycle.c` |
| **FLUX.1-schnell (12B MMDiT) & QLoRA Engine** | CLIP-L Byte-BPE & T5 SentencePiece Viterbi tokenizers, CLIP-L + T5-XXL encoders, 16-ch AutoencoderKL, 57-block MMDiT w/ 3D RoPE, FIPS 180-4 SHA-256, Multi-LoRA (`.rlora`/`.safetensors`), block-checkpointed QLoRA trainer | `src/gen/flux_*.c` |

### 17. Distributed (MPI) & GPU Compute (CUDA / Metal)
| Algorithm / Mechanism | Method & Key Details | Source |
| :--- | :--- | :--- |
| **MPI Bridge & Distributed Stencil / SpMV** | 12-fn MPI shim (`loopback` oracle + real MPI), ascending-rank deterministic `allreduce_sum_f64`, row-block distributed CSR SpMV, non-blocking 2D halo-exchange stencil | `src/extras/mpi_ctx.c`, `mpi_real.c`, `src/core/dist.c` |
| **Unified GPU Bridge & Async Command Batches** | Self-registering backend ABI (`cpu` oracle + `cuda` + `metal`), `RCRE_GpuBatch` async submission, grow-only staging reuse | `src/extras/gpu_ctx.c`, `gpu_stub.c` |
| **NVIDIA CUDA Compute Kernels** | Deterministic tiled shared-memory GEMM (`F32`/`F64`), CSR SpMV, AXPY/XPBY/MUL, fixed-tree DOT, device-resident batched Jacobi-PCG updates, bit-exact Philox-4x32-10 | `src/extras/gpu_cuda.c`, `gpu_kernels.cu` |
| **Apple Metal + MPS Acceleration** | Zero-copy mmap unified-memory buffers, GPU `F32`/`BF16`/`Q4_0`/`Q8_0` $\to$ `F16` dequant, `MPSMatrixMultiplication`, Metal Flash-style MHSA | `src/extras/gpu_metal.m` |

### 18. 2D Image Reconstruction Engine (`src/recon/`)
| Algorithm / Mechanism | Method & Key Details | Source |
| :--- | :--- | :--- |
| **`RCRE_ReconOp` Forward/Adjoint ABI, Metrics & Phantoms** | Identity, 2D Blur PSF (exact adjoint for Reflect/Zero/Circular), Mask, and Box/PSF Downsample operators; Gaussian/Motion/Disk PSFs; Neumaier MSE/PSNR, Wang-2004 SSIM, NRMSE; Shepp–Logan & geometric phantoms; PCG64 Gaussian & Poisson noise | `src/recon/recon_ops.c` |
| **Richardson–Lucy & RL-TV Deconvolution** | Multiplicative Poisson-ML deconvolution over any `RCRE_ReconOp` with optional Dey (2006) isotropic TV damping | `src/recon/deconv.c` |
| **Alternating Blind Deconvolution** | Joint MAP alternation of sharp image and unknown PSF with non-negative unit-sum simplex projection & center-of-mass recentering | `src/recon/deconv.c` |
| **SAT-Accelerated Non-Local Means (NLM)** | 2D Summed-Area Table $\mathcal{O}(1)$ patch distance evaluation with bit-identical serial & `RCRE_ThreadPool` execution | `src/recon/denoise.c` |
| **2-Stage BM3D / CBM3D Collaborative Filtering** | Stage 1 block-matching 2D DCT + 1D WHT hard thresholding; Stage 2 empirical collaborative Wiener filter; orthonormal Opponent RGB transform | `src/recon/denoise.c` |
| **Telea FMM & Harmonic / Biharmonic PDE Inpainting** | Arena min-heap Eikonal Fast Marching transport (Telea 2004); Red-Black SOR Harmonic ($\Delta u = 0$) & damped 13-point Biharmonic ($\Delta^2 u = 0$) solvers | `src/recon/inpaint.c` |
| **Criminisi Exemplar & PatchMatch Inpainting** | Confidence × isophote priority patch copying (Criminisi 2004); Barnes et al. randomized PatchMatch NNF & iterative patch-voting inpainting | `src/recon/inpaint.c` |
| **Subpixel Shift Registration & Multi-Frame SR (MFSR)** | Pre-smoothed analytical-derivative Gauss–Newton subpixel translation alignment + Iterative Back-Projection (IBP) with Huber-TV MAP fusion | `src/recon/mfsr.c` |
| **Chambolle TV Prox, TV-ADMM & Chambolle–Pock PDHG** | Chambolle (2004) isotropic TV prox ($\tau \le 1/8$), matrix-free CG TV-ADMM, and over-relaxed Primal-Dual Hybrid Gradient (PDHG) over `RCRE_ReconOp` | `src/recon/pnp.c` |
| **Plug-and-Play (PnP-ADMM / PnP-FISTA) & RED** | `RCRE_ReconDenoiser` plugin ABI wired to TV, NLM, BM3D, and trained `RCRE_ConvAE` denoising autoencoder | `src/recon/pnp.c` |
| **Deep Image Prior (DIP)** | Zero-dataset single-image reconstruction optimizing untrained `RCRE_TinyUNet` against `RCRE_ReconOp` exact adjoint VJP + input jitter + AdamW + EMA | `src/recon/dip.c` |
| **Unrolled Proximal Network (`ISTA-Net`)** | $K$-stage unrolled proximal gradient network with custom differentiable linear-operator step tape node, residual conv prox blocks & SafeTensors I/O | `src/recon/unrolled.c` |
| **Diffusion Posterior Sampling (`DDNM` / `DDNM+` & `DPS`)** | Range-nullspace projection (`DDNM`/`DDNM+`) and full-tape likelihood-score guidance (`DPS`) over pretrained `RCRE_TinyUNet` diffusion schedules | `src/recon/diff_recon.c` |

### 19. Project-Specific Algorithms (`projects/`)
| Algorithm / Mechanism | Method & Key Details | Project Path |
| :--- | :--- | :--- |
| **Hybrid Strassen–Winograd Matrix Multiply** | 15-addition Winograd recursion (`F64`/`F32`), odd-dimension peeling, HAL BLIS cutoff fallback, 7-way ThreadPool dispatch | `projects/rcre-strassen/src/strassen.c` |
| **UMAP, Barnes–Hut t-SNE & PaCMAP** | Fuzzy simplicial set SGD (UMAP), 2D quadtree repulsion + perplexity search (t-SNE), 3-tier near/mid-near/further pair annealing (PaCMAP) | `projects/rcre_manifold/src/manifold.c` |
| **GBDT Quantile-Histogram GBDT Trainer** | Second-order Newton leaf updates ($\alpha/\lambda/\gamma$), 256-bin quantile histograms, learned NaN default routing, regression/logistic/softmax | `projects/rcre_gbdt/src/xgb_*.c` |
| **Document Super-Resolution & OCR Restoration** | Separable Lanczos-3 & Bicubic ($a=-0.5$), $\mathcal{O}(N)$ Integral-Image Guided Filter, FFT-Wiener Deconvolution, Projection-Profile Deskew, CLAHE, Otsu & Local Adaptive Thresholding, SSIM/PSNR | `projects/document_super_resolution/src/sr_*.c` |
| **Reversible Integer Wavelet Codec (`RDWT`)** | Multi-level 2D LeGall 5/3 integer-to-integer lifting DWT, dead-zone quantization, run-length entropy coding | `projects/wavelet_compression/wavelet_codec.c` |
| **Block-Patch PCA Image Codec (`.rpca`)** | $B\times B$ spatial patch PCA compression with per-component 8-bit uniform quantization | `projects/pca_compression/pca_compressor.c` |
| **Random-Hyperplane LSH Multimodal Search** | 64-bit Gaussian hyperplane LSH, multi-probe Hamming candidate retrieval, SIMD cosine/MIPS/L2 re-ranking | `projects/omnisearch_hash/src/` |
| **Bitboard & $D_4$-Symmetry N-Queens Solvers** | Explicit-stack Naive, $\mathcal{O}(1)$ bitwise bitboard, and $D_4$ mirror-pruned canonical fundamental solution solvers | `projects/rcre_nqueens/src/nqueens_core.c` |
| **Qwen4-35B-A3B Native Metal LLM Engine** | Single-CommandBuffer Metal forward pass: 4-stream Hyper-Connections, Gated DeltaNet recurrence, QSA 16:2 GQA, 256-Expert Top-8 MoE, `F_NOCACHE` NVMe-streamed 20B PLE/Engram | `projects/inference-engine/src/qwen4_metal.m` |
| **BitNet b1.58-2B-4T Native CPU/Metal LLM Engine** | SafeTensors/GGUF ternary loader, `BF16` embeddings, `Q8_0` tied head, `F16` KV-cache, `B=8` batched `TL1` CPU prefill, pure-C23 Llama-3 128K BPE tokenizer, and single-CommandBuffer Apple Metal GPU backend (`BM=4` tiled prefill + 10 MSL kernels) | `projects/rcre_bitnet/src/` |
| **ISO QR Encoder, Reed–Solomon & Dithering** | ISO/IEC 18004 QR (v1–v10, GF(256) Reed–Solomon ECC, BCH format, N1–N4 masks), serpentine Floyd–Steinberg dithering, Porter–Duff compositing, EXIF TIFF/IFD parser | `projects/rcre_img/src/` |
| **FACS Facial Expression Pipeline** | YCbCr skin-locus + SAT face detector & NMS, 13-point dark-valley landmarks, FACS Action Units, 6-class softmax classifier | `projects/facial_expression_analysis/` |
| **Spatial Pyramid Visual Search** | 4×4 RGB color moments + Sobel edge energy 64-D visual descriptor paired with HNSW | `projects/reverse_image_search/` |
| **Galton Board Monte Carlo & $\chi^2$ Engine** | `xoshiro256**` PRNG, unrolled Bernoulli lattice, exact log-gamma Binomial PMF, Pearson $\chi^2$ goodness-of-fit via incomplete gamma | `projects/rcre_galtonboard/src/galton_core.c` |

---

## 🎯 Target Algorithms to Implement (Next Phase)

> **Next-Phase Roadmap Tracker:** Every algorithm currently built and verified in RCRE (including **Phases R0–R5** of the 2D Image Reconstruction Engine above) is listed in the catalog. Below is the companion tracker for **Phases R6+ (2D Tomography/CS-MRI and 3D Volumetric & Scene Reconstruction)**.

| Phase | Domain | Target Algorithm | Planned Scope / Notes | Status |
| :---: | :--- | :--- | :--- | :---: |
| **R6** | 2D Tomography (1A) | **Radon Transform & Filtered Back-Projection (FBP)** | Parallel-beam sinogram forward/adjoint operator + Ram–Lak / Shepp–Logan / Hann ramp filters | `Planned` |
| **R6** | 2D Tomography (1A) | **SART, SIRT, MLEM & OSEM** | Algebraic & Poisson-ML iterative tomographic solvers over `RCRE_ReconOp` | `Planned` |
| **R6** | 2D CS-MRI & Optics (1B) | **Undersampled 2D $k$-Space CS-MRI & Phase Retrieval** | Variable-density FFT mask operator ($\ell_1$-Wavelet / TV via FISTA/ADMM) + Gerchberg–Saxton & Fienup HIO | `Planned` |
| **R7** | 3D Volumetric (2A/2C) | **3D FDK Cone-Beam CT, TSDF Fusion & Marching Cubes** | 3D cone-beam back-projection, projective TSDF voxel integration, and isosurface mesh extraction | `Planned` |
| **R7** | 3D Surface (2B/2C) | **Screened Poisson Surface & Photometric Stereo** | Oriented point-cloud watertight surface reconstruction & Woodham + Frankot–Chellappa normal integration | `Planned` |
| **R8** | 3D Scene & Rendering (2B/2D) | **SfM + Bundle Adjustment, ICP, PatchMatch MVS, Instant-NGP & 3DGS** | Multi-view 3D geometry, multiresolution hash-grid NeRF, and differentiable 3D Gaussian Splatting | `Planned` |
