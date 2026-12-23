/**
 * @file cpu_probe.c
 * @brief Dynamic Runtime CPU Capability & SIMD ISA Probing
 * 
 * Satisfies HAL-REQ-01.
 */

#include "rcre.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdatomic.h>
#include <unistd.h>

#if defined(__APPLE__)
#include <sys/sysctl.h>
#elif defined(__linux__) && (defined(__x86_64__) || defined(_M_X64) || defined(__i386__))
#include <cpuid.h>
#elif defined(__linux__) && defined(__aarch64__) && !defined(RCRE_FREESTANDING)
#include <sys/auxv.h>
#endif

static atomic_bool s_probed = false;
static uint32_t s_features = 0;
static char s_brand[128] = "Unknown CPU";
static RCRE_CpuTopology s_topology = { 1, 1, 0, 1, 0, 32768, 262144, 0, 64 };

static uint32_t probe_env_positive_u32(const char* name) {
    const char* v = getenv(name);
    if (!v || v[0] == '\0') return 0;
    char* end = nullptr;
    unsigned long parsed = strtoul(v, &end, 10);
    if (end == v || parsed == 0 || parsed > 65535UL) return 0;
    return (uint32_t)parsed;
}

#if defined(__linux__) && !defined(RCRE_FREESTANDING)
static uint32_t probe_parse_cache_bytes(const char* text) {
    if (!text || text[0] == '\0') return 0;
    char* end = nullptr;
    unsigned long long val = strtoull(text, &end, 10);
    if (end == text || val == 0) return 0;
    if (*end == 'K' || *end == 'k') val *= 1024ULL;
    else if (*end == 'M' || *end == 'm') val *= 1024ULL * 1024ULL;
    else if (*end == 'G' || *end == 'g') val *= 1024ULL * 1024ULL * 1024ULL;
    if (val > 0xFFFFFFFFULL) return 0xFFFFFFFFU;
    return (uint32_t)val;
}

static bool probe_read_small_file(const char* path, char* buf, size_t cap) {
    FILE* f = fopen(path, "r");
    if (!f) return false;
    bool ok = (fgets(buf, (int)cap, f) != nullptr);
    fclose(f);
    if (ok) {
        size_t n = strlen(buf);
        while (n > 0 && (buf[n - 1] == '\n' || buf[n - 1] == '\r' || buf[n - 1] == ' ')) {
            buf[--n] = '\0';
        }
    }
    return ok;
}

static void probe_linux_caches(uint32_t* l1d, uint32_t* l2, uint32_t* l3, uint32_t* line) {
    for (int idx = 0; idx < 8; ++idx) {
        char path[128];
        char buf[64];
        snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu0/cache/index%d/level", idx);
        if (!probe_read_small_file(path, buf, sizeof(buf))) break;
        int level = atoi(buf);

        snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu0/cache/index%d/type", idx);
        if (!probe_read_small_file(path, buf, sizeof(buf))) continue;
        if (strcmp(buf, "Instruction") == 0) continue;

        snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu0/cache/index%d/size", idx);
        uint32_t sz = probe_read_small_file(path, buf, sizeof(buf))
                    ? probe_parse_cache_bytes(buf) : 0;

        snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu0/cache/index%d/coherency_line_size", idx);
        uint32_t cl = probe_read_small_file(path, buf, sizeof(buf))
                    ? (uint32_t)strtoul(buf, nullptr, 10) : 0;

        if (level == 1 && sz > 0) *l1d = sz;
        else if (level == 2 && sz > 0) *l2 = sz;
        else if (level == 3 && sz > 0) *l3 = sz;
        if (level == 1 && cl >= 32 && cl <= 256) *line = cl;
    }

#ifdef _SC_LEVEL1_DCACHE_SIZE
    if (*l1d == 0) {
        long v = sysconf(_SC_LEVEL1_DCACHE_SIZE);
        if (v > 0) *l1d = (uint32_t)v;
    }
#endif
#ifdef _SC_LEVEL2_CACHE_SIZE
    if (*l2 == 0) {
        long v = sysconf(_SC_LEVEL2_CACHE_SIZE);
        if (v > 0) *l2 = (uint32_t)v;
    }
#endif
#ifdef _SC_LEVEL3_CACHE_SIZE
    if (*l3 == 0) {
        long v = sysconf(_SC_LEVEL3_CACHE_SIZE);
        if (v > 0) *l3 = (uint32_t)v;
    }
#endif
#ifdef _SC_LEVEL1_DCACHE_LINESIZE
    if (*line == 0) {
        long v = sysconf(_SC_LEVEL1_DCACHE_LINESIZE);
        if (v >= 32 && v <= 256) *line = (uint32_t)v;
    }
#endif
}

static uint32_t probe_linux_cgroup_quota_cores(uint32_t host_cores) {
    /* cgroup v2: /sys/fs/cgroup/cpu.max format: "<quota_us> <period_us>" or "max 100000" */
    FILE* f = fopen("/sys/fs/cgroup/cpu.max", "r");
    if (f) {
        char quota_tok[32] = {0};
        unsigned long long period = 0;
        if (fscanf(f, "%31s %llu", quota_tok, &period) == 2 && period > 0) {
            if (strcmp(quota_tok, "max") != 0) {
                unsigned long long quota = strtoull(quota_tok, nullptr, 10);
                if (quota > 0) {
                    fclose(f);
                    uint32_t c = (uint32_t)((quota + period - 1ULL) / period);
                    if (c == 0) c = 1;
                    return (c < host_cores) ? c : host_cores;
                }
            }
        }
        fclose(f);
    }
    return host_cores;
}
#endif

static void probe_topology(void) {
    uint32_t logical = 1;
#if defined(_SC_NPROCESSORS_ONLN)
    long nprocs = sysconf(_SC_NPROCESSORS_ONLN);
    if (nprocs > 0) logical = (uint32_t)nprocs;
#endif

    uint32_t perf = logical;
    uint32_t eff  = 0;
    uint32_t quota = logical;
    uint64_t ram_bytes = 0;

    uint32_t l1d_bytes = 0;
    uint32_t l2_bytes = 0;
    uint32_t l3_bytes = 0;
    uint32_t line_bytes = 0;

#if defined(__APPLE__)
    int p_val = 0, e_val = 0;
    size_t sz_p = sizeof(p_val), sz_e = sizeof(e_val);
    if (sysctlbyname("hw.perflevel0.physicalcpu", &p_val, &sz_p, nullptr, 0) == 0 && p_val > 0) {
        perf = (uint32_t)p_val;
        if (sysctlbyname("hw.perflevel1.physicalcpu", &e_val, &sz_e, nullptr, 0) == 0 && e_val >= 0) {
            eff = (uint32_t)e_val;
        }
    }
    uint64_t mem64 = 0;
    size_t sz_mem = sizeof(mem64);
    if (sysctlbyname("hw.memsize", &mem64, &sz_mem, nullptr, 0) == 0) {
        ram_bytes = mem64;
    }
    uint64_t cval = 0;
    size_t sz_c = sizeof(cval);
    if (sysctlbyname("hw.perflevel0.l1dcachesize", &cval, &sz_c, nullptr, 0) == 0 && cval > 0) {
        l1d_bytes = (uint32_t)cval;
    } else {
        cval = 0; sz_c = sizeof(cval);
        if (sysctlbyname("hw.l1dcachesize", &cval, &sz_c, nullptr, 0) == 0 && cval > 0) {
            l1d_bytes = (uint32_t)cval;
        }
    }
    cval = 0; sz_c = sizeof(cval);
    if (sysctlbyname("hw.perflevel0.l2cachesize", &cval, &sz_c, nullptr, 0) == 0 && cval > 0) {
        l2_bytes = (uint32_t)cval;
    } else {
        cval = 0; sz_c = sizeof(cval);
        if (sysctlbyname("hw.l2cachesize", &cval, &sz_c, nullptr, 0) == 0 && cval > 0) {
            l2_bytes = (uint32_t)cval;
        }
    }
    cval = 0; sz_c = sizeof(cval);
    if (sysctlbyname("hw.l3cachesize", &cval, &sz_c, nullptr, 0) == 0 && cval > 0) {
        l3_bytes = (uint32_t)cval;
    }
    cval = 0; sz_c = sizeof(cval);
    if (sysctlbyname("hw.cachelinesize", &cval, &sz_c, nullptr, 0) == 0 && cval >= 32 && cval <= 256) {
        line_bytes = (uint32_t)cval;
    }
#elif defined(__linux__) && !defined(RCRE_FREESTANDING)
    quota = probe_linux_cgroup_quota_cores(logical);
    long pages = sysconf(_SC_PHYS_PAGES);
    long page_sz = sysconf(_SC_PAGESIZE);
    if (pages > 0 && page_sz > 0) {
        ram_bytes = (uint64_t)pages * (uint64_t)page_sz;
    }
    probe_linux_caches(&l1d_bytes, &l2_bytes, &l3_bytes, &line_bytes);
#endif

    if (l1d_bytes == 0) l1d_bytes = 32768U;
    if (l2_bytes == 0)  l2_bytes  = 262144U;
    if (line_bytes == 0) line_bytes = 64U;

    /* Respect HPC scheduler per-allocation limits if narrower than cgroup/host */
    uint32_t slurm_cpus = probe_env_positive_u32("SLURM_CPUS_ON_NODE");
    if (slurm_cpus == 0) {
        slurm_cpus = probe_env_positive_u32("SLURM_CPUS_PER_TASK");
    }
    if (slurm_cpus > 0 && slurm_cpus < quota) {
        quota = slurm_cpus;
    }

    s_topology.logical_cores         = logical;
    s_topology.perf_cores            = perf;
    s_topology.eff_cores             = eff;
    s_topology.effective_quota_cores = (quota > 0) ? quota : 1;
    s_topology.total_ram_bytes       = ram_bytes;
    s_topology.l1d_bytes             = l1d_bytes;
    s_topology.l2_bytes              = l2_bytes;
    s_topology.l3_bytes              = l3_bytes;
    s_topology.cache_line_bytes      = line_bytes;
}

static void probe_cpu(void) {
    uint32_t feats = RCRE_CPU_FEAT_SCALAR;

#if defined(__ARM_NEON) || defined(__aarch64__) || defined(_M_ARM64)
    feats |= RCRE_CPU_FEAT_NEON;
#endif
#if defined(__ARM_FEATURE_DOTPROD)
    feats |= RCRE_CPU_FEAT_ARM_DOTPROD;
#endif
#if defined(__ARM_FEATURE_BF16)
    feats |= RCRE_CPU_FEAT_ARM_BF16;
#endif
#if defined(__ARM_FEATURE_MATMUL_INT8)
    feats |= RCRE_CPU_FEAT_ARM_I8MM;
#endif
#if defined(__ARM_FEATURE_SVE2)
    feats |= RCRE_CPU_FEAT_ARM_SVE2;
#endif

#if defined(__APPLE__) && (defined(__aarch64__) || defined(__arm64__))
    {
        int val = 0;
        size_t sz = sizeof(val);
        if (sysctlbyname("hw.optional.arm.FEAT_DotProd", &val, &sz, nullptr, 0) == 0 && val) {
            feats |= RCRE_CPU_FEAT_ARM_DOTPROD;
        }
        val = 0; sz = sizeof(val);
        if (sysctlbyname("hw.optional.arm.FEAT_BF16", &val, &sz, nullptr, 0) == 0 && val) {
            feats |= RCRE_CPU_FEAT_ARM_BF16;
        }
        val = 0; sz = sizeof(val);
        if (sysctlbyname("hw.optional.arm.FEAT_I8MM", &val, &sz, nullptr, 0) == 0 && val) {
            feats |= RCRE_CPU_FEAT_ARM_I8MM;
        }
    }
#elif defined(__linux__) && defined(__aarch64__) && !defined(RCRE_FREESTANDING)
    {
        #ifndef HWCAP_ASIMDDP
        #define RCRE_HWCAP_ASIMDDP (1UL << 20)
        #else
        #define RCRE_HWCAP_ASIMDDP HWCAP_ASIMDDP
        #endif
        #ifndef HWCAP2_I8MM
        #define RCRE_HWCAP2_I8MM (1UL << 13)
        #else
        #define RCRE_HWCAP2_I8MM HWCAP2_I8MM
        #endif
        #ifndef HWCAP2_BF16
        #define RCRE_HWCAP2_BF16 (1UL << 14)
        #else
        #define RCRE_HWCAP2_BF16 HWCAP2_BF16
        #endif
        unsigned long hwcap = getauxval(AT_HWCAP);
        unsigned long hwcap2 = getauxval(AT_HWCAP2);
        if (hwcap & RCRE_HWCAP_ASIMDDP) feats |= RCRE_CPU_FEAT_ARM_DOTPROD;
        if (hwcap2 & RCRE_HWCAP2_BF16)  feats |= RCRE_CPU_FEAT_ARM_BF16;
        if (hwcap2 & RCRE_HWCAP2_I8MM)  feats |= RCRE_CPU_FEAT_ARM_I8MM;
        #undef RCRE_HWCAP_ASIMDDP
        #undef RCRE_HWCAP2_I8MM
        #undef RCRE_HWCAP2_BF16
    }
#endif

#if defined(__wasm_simd128__)
    feats |= RCRE_CPU_FEAT_WASM_SIMD;
#endif

#if defined(__APPLE__)
    size_t len = sizeof(s_brand);
    if (sysctlbyname("machdep.cpu.brand_string", s_brand, &len, NULL, 0) != 0) {
        (void)rcre_cstr_copy_bounded(s_brand, sizeof(s_brand), RCRE_STR("Apple Silicon"));
    }
#elif (defined(__x86_64__) || defined(_M_X64) || defined(__i386__)) && !defined(_MSC_VER)
    /* x86 CPUID feature detection */
    unsigned int eax, ebx, ecx, edx;
    if (__get_cpuid(1, &eax, &ebx, &ecx, &edx)) {
        if (ecx & (1 << 12)) {
            feats |= RCRE_CPU_FEAT_FMA;
        }
    }
    if (__get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx)) {
        unsigned int max_leaf7 = eax;
        if (ebx & (1 << 5)) {
            feats |= RCRE_CPU_FEAT_AVX2;
        }
        if (ebx & (1 << 16)) {
            feats |= RCRE_CPU_FEAT_AVX512F;
        }
        if (max_leaf7 >= 1 && __get_cpuid_count(7, 1, &eax, &ebx, &ecx, &edx)) {
            if (eax & (1 << 5)) {
                feats |= RCRE_CPU_FEAT_AVX512_BF16;
            }
        }
    }

    /* Probe brand string via extended cpuid leaves */
    unsigned int brand_regs[12];
    if (__get_cpuid(0x80000000, &eax, &ebx, &ecx, &edx) && eax >= 0x80000004) {
        __get_cpuid(0x80000002, &brand_regs[0], &brand_regs[1], &brand_regs[2], &brand_regs[3]);
        __get_cpuid(0x80000003, &brand_regs[4], &brand_regs[5], &brand_regs[6], &brand_regs[7]);
        __get_cpuid(0x80000004, &brand_regs[8], &brand_regs[9], &brand_regs[10], &brand_regs[11]);
        memcpy(s_brand, brand_regs, sizeof(brand_regs));
        s_brand[sizeof(s_brand) - 1] = '\0';
    } else {
        (void)rcre_cstr_copy_bounded(s_brand, sizeof(s_brand), RCRE_STR("Generic x86 CPU"));
    }
#elif defined(__EMSCRIPTEN__)
    (void)rcre_cstr_copy_bounded(s_brand, sizeof(s_brand), RCRE_STR("WebAssembly Runtime"));
#else
    (void)rcre_cstr_copy_bounded(s_brand, sizeof(s_brand), RCRE_STR("Generic Host CPU"));
#endif

    probe_topology();
    s_features = feats;
    atomic_store(&s_probed, true);
}

uint32_t rcre_cpu_get_features(void) {
    if (!atomic_load(&s_probed)) {
        probe_cpu();
    }
    return s_features;
}

const char* rcre_cpu_get_brand(void) {
    if (!atomic_load(&s_probed)) {
        probe_cpu();
    }
    return s_brand;
}

RCRE_CpuTopology rcre_cpu_get_topology(void) {
    if (!atomic_load(&s_probed)) {
        probe_cpu();
    }
    return s_topology;
}

int rcre_cpu_get_memory_pressure(void) {
#if defined(__APPLE__)
    /* XNU memorystatus levels: 1 = NORMAL, 2 = WARN, 4 = CRITICAL */
    int level = 1;
    size_t sz = sizeof(level);
    if (sysctlbyname("kern.memorystatus_vm_pressure_level", &level, &sz, nullptr, 0) == 0) {
        if (level >= 4) return 2;
        if (level >= 2) return 1;
    }
    return 0;
#elif defined(__linux__)
    /* Check Linux PSI (/proc/pressure/memory) first */
    FILE* psi = fopen("/proc/pressure/memory", "r");
    if (psi) {
        char line[128];
        double avg10 = 0.0;
        while (fgets(line, sizeof(line), psi)) {
            if (strncmp(line, "full ", 5) == 0 && sscanf(line, "full avg10=%lf", &avg10) == 1) {
                if (avg10 >= 20.0) { fclose(psi); return 2; }
                if (avg10 >= 5.0)  { fclose(psi); return 1; }
            }
        }
        fclose(psi);
    }
    /* Fallback to MemAvailable / MemTotal ratio in /proc/meminfo */
    FILE* mi = fopen("/proc/meminfo", "r");
    if (mi) {
        char key[64];
        unsigned long long val = 0;
        unsigned long long mem_total = 0, mem_avail = 0;
        char unit[32];
        while (fscanf(mi, "%63s %llu %31s", key, &val, unit) >= 2) {
            if (strcmp(key, "MemTotal:") == 0) mem_total = val;
            else if (strcmp(key, "MemAvailable:") == 0) mem_avail = val;
            if (mem_total > 0 && mem_avail > 0) break;
        }
        fclose(mi);
        if (mem_total > 0 && mem_avail > 0) {
            if (mem_avail * 25ULL < mem_total) return 2; /* < 4% free */
            if (mem_avail * 10ULL < mem_total) return 1; /* < 10% free */
        }
    }
    return 0;
#else
    return 0;
#endif
}
