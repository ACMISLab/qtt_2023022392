/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6772
 * Dataset record id: teacher::codenet_46ae23520cfc7f84_variant_a::grounded_direct_v1
 * sample_id: codenet_46ae23520cfc7f84_variant_a
 * split: val
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
 * profile_bucket: vec1d_int
 *
 * The scalar implementation is kept in a disabled block so this file
 * can still be opened or compiled with only the active RVV function visible.
 */

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#include <math.h>
#include <riscv_vector.h>

/* ===== Scalar function from the prompt ===== */
#if 0
unsigned long long count_bounded_patterns_1d(const int *bounds, int n, int target, unsigned long long *workspace) {
    if (!bounds || !workspace || n <= 0 || target < 0) {
        return 0ULL;
    }

    unsigned long long *dp = workspace;
    unsigned long long *next = workspace + (target + 1);

    for (int s = 0; s <= target; ++s) {
        dp[s] = 0ULL;
        next[s] = 0ULL;
    }
    dp[0] = 1ULL;

    for (int k = 0; k < n; ++k) {
        int minUsbl = bounds[k * 2];
        int maxUsbl = bounds[k * 2 + 1];

        if (maxUsbl < minUsbl) {
            return 0ULL;
        }
        if (minUsbl > target) {
            return 0ULL;
        }

        for (int s = 0; s <= target; ++s) {
            next[s] = 0ULL;
        }

        for (int s = 0; s <= target; ++s) {
            unsigned long long base = dp[s];
            if (base == 0ULL) {
                continue;
            }

            if (s + minUsbl > target) {
                continue;
            }

            int upper = maxUsbl;
            if (s + upper > target) {
                upper = target - s;
            }

            for (int v = minUsbl; v <= upper; ++v) {
                next[s + v] += base;
            }
        }

        for (int s = 0; s <= target; ++s) {
            dp[s] = next[s];
        }
    }

    return dp[target];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
unsigned long long count_bounded_patterns_1d(const int *bounds, int n, int target, unsigned long long *workspace)
{
    if (!bounds || !workspace || n <= 0 || target < 0) {
        return 0ULL;
    }

    uint64_t *dp = (uint64_t *)workspace;
    uint64_t *next = (uint64_t *)(workspace + (size_t)(target + 1));
    const int len = target + 1;

    for (int i = 0; i < len;) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(len - i));
        vuint64m1_t z = __riscv_vmv_v_x_u64m1(0, vl);
        __riscv_vse64_v_u64m1(dp + i, z, vl);
        __riscv_vse64_v_u64m1(next + i, z, vl);
        i += (int)vl;
    }
    dp[0] = 1ULL;

    for (int k = 0; k < n; ++k) {
        int minUsbl = bounds[k * 2];
        int maxUsbl = bounds[k * 2 + 1];

        if (maxUsbl < minUsbl) {
            return 0ULL;
        }
        if (minUsbl > target) {
            return 0ULL;
        }

        for (int i = 0; i < len;) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(len - i));
            vuint64m1_t z = __riscv_vmv_v_x_u64m1(0, vl);
            __riscv_vse64_v_u64m1(next + i, z, vl);
            i += (int)vl;
        }

        for (int s = 0; s <= target; ++s) {
            uint64_t base = dp[s];
            if (base == 0ULL) {
                continue;
            }
            if (s + minUsbl > target) {
                continue;
            }

            int upper = maxUsbl;
            if (s + upper > target) {
                upper = target - s;
            }

            int start = s + minUsbl;
            int count = upper - minUsbl + 1;
            for (int off = 0; off < count;) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)(count - off));
                vuint64m1_t vn = __riscv_vle64_v_u64m1(next + start + off, vl);
                vn = __riscv_vadd_vx_u64m1(vn, base, vl);
                __riscv_vse64_v_u64m1(next + start + off, vn, vl);
                off += (int)vl;
            }
        }

        for (int i = 0; i < len;) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(len - i));
            vuint64m1_t vn = __riscv_vle64_v_u64m1(next + i, vl);
            __riscv_vse64_v_u64m1(dp + i, vn, vl);
            i += (int)vl;
        }
    }

    return dp[target];
}
