/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6538
 * Dataset record id: teacher::codenet_1e2dd267be5e898b_variant_a::invalid_symbol_blacklist_retry_v1
 * sample_id: codenet_1e2dd267be5e898b_variant_a
 * split: train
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
int count_strided_increasing_combinations(const int *input, int n, int stride, int target, int *dp) {
    if (!input || !dp || n <= 0 || stride <= 0 || target <= 0) {
        return 0;
    }

    int width = target + 1;
    for (int i = 0; i < n; ++i) {
        int base = i * width;
        for (int s = 0; s <= target; ++s) {
            dp[base + s] = 0;
        }
    }

    for (int i = 0; i < n; i += stride) {
        int vi = *(input + i);
        if (vi <= 0 || vi > target) {
            continue;
        }

        int base_i = i * width;
        dp[base_i + vi] = 1;

        for (int j = 0; j < i; j += stride) {
            int vj = *(input + j);
            if (vj >= vi) {
                continue;
            }

            int base_j = j * width;
            for (int sum = vi + 1; sum <= target; ++sum) {
                int prev = dp[base_j + (sum - vi)];
                if (prev == 0) {
                    continue;
                }

                long long next = (long long)dp[base_i + sum] + (long long)prev;
                dp[base_i + sum] = next > 2147483647LL ? 2147483647 : (int)next;
            }
        }
    }

    int total = 0;
    for (int i = 0; i < n; i += stride) {
        int ways = dp[i * width + target];
        if (ways == 0) {
            continue;
        }

        long long next_total = (long long)total + (long long)ways;
        total = next_total > 2147483647LL ? 2147483647 : (int)next_total;
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_strided_increasing_combinations(const int *input, int n, int stride, int target, int *dp)
{
    if (!input || !dp || n <= 0 || stride <= 0 || target <= 0) {
        return 0;
    }

    int width = target + 1;

    for (int i = 0; i < n; ++i) {
        int *row = dp + i * width;
        for (int s = 0; s < width; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(width - s));
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(row + s, vz, vl);
            s += (int)vl;
        }
    }

    for (int i = 0; i < n; i += stride) {
        int vi = *(input + i);
        if (vi <= 0 || vi > target) {
            continue;
        }

        int base_i = i * width;
        dp[base_i + vi] = 1;

        int count = target - vi;
        if (count <= 0) {
            continue;
        }

        int *dst = dp + base_i + vi + 1;

        for (int j = 0; j < i; j += stride) {
            int vj = *(input + j);
            if (vj >= vi) {
                continue;
            }

            int base_j = j * width;
            const int *src = dp + base_j + 1;

            for (int off = 0; off < count; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(count - off));
                vint32m1_t vsrc = __riscv_vle32_v_i32m1(src + off, vl);
                vint32m1_t vdst = __riscv_vle32_v_i32m1(dst + off, vl);
                vint32m1_t vsum = __riscv_vadd_vv_i32m1(vdst, vsrc, vl);
                vbool32_t mover = __riscv_vmslt_vx_i32m1_b32(vsum, 0, vl);
                vsum = __riscv_vmerge_vxm_i32m1(vsum, 2147483647, mover, vl);
                __riscv_vse32_v_i32m1(dst + off, vsum, vl);
                off += (int)vl;
            }
        }
    }

    int total = 0;
    for (int i = 0; i < n; i += stride) {
        int ways = dp[i * width + target];
        if (ways == 0) {
            continue;
        }

        long long next_total = (long long)total + (long long)ways;
        total = next_total > 2147483647LL ? 2147483647 : (int)next_total;
    }

    return total;
}
