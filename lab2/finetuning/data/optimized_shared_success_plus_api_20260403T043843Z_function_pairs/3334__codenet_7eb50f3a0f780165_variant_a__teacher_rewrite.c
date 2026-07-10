/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3334
 * Dataset record id: teacher::codenet_7eb50f3a0f780165_variant_a::grounded_direct_v1
 * sample_id: codenet_7eb50f3a0f780165_variant_a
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
long long count_strided_sum_paths(const int *a, int n, int target, int step, long long *dp) {
    if (a == 0 || dp == 0 || n <= 0 || target < 0 || step <= 0) {
        return 0;
    }

    int width = target + 1;
    int cells = n * width;
    for (int idx = 0; idx < cells; ++idx) {
        dp[idx] = 0;
    }

    for (int i = 0; i < n; ++i) {
        int v = a[i];
        if (v >= 0 && v <= target) {
            dp[i * width + v] += 1;
        }
    }

    long long total = 0;
    for (int i = 0; i < n; ++i) {
        long long *row = dp + i * width;
        for (int sum = 0; sum <= target; ++sum) {
            long long ways = row[sum];
            if (ways == 0) {
                continue;
            }
            if (sum == target) {
                total += ways;
                continue;
            }
            for (int j = i + step; j < n; j += step) {
                int v = a[j];
                if (v < 0) {
                    continue;
                }
                int next = sum + v;
                if (next <= target) {
                    dp[j * width + next] += ways;
                }
            }
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long count_strided_sum_paths(const int *a, int n, int target, int step, long long *dp)
{
    if (a == 0 || dp == 0 || n <= 0 || target < 0 || step <= 0) {
        return 0;
    }

    int width = target + 1;
    int cells = n * width;

    {
        int idx = 0;
        while (idx < cells) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(cells - idx));
            vint64m1_t vz = __riscv_vmv_v_x_i64m1(0, vl);
            __riscv_vse64_v_i64m1((int64_t *)(dp + idx), vz, vl);
            idx += (int)vl;
        }
    }

    for (int r = 0; r < step && r < n; ++r) {
        long long acc[width];

        {
            int k = 0;
            while (k < width) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)(width - k));
                vint64m1_t vz = __riscv_vmv_v_x_i64m1(0, vl);
                __riscv_vse64_v_i64m1((int64_t *)(acc + k), vz, vl);
                k += (int)vl;
            }
        }

        for (int j = r; j < n; j += step) {
            int v = a[j];
            if ((unsigned)v > (unsigned)target) {
                continue;
            }

            long long *row = dp + (long long)j * (long long)width;
            int limit = width - v;

            {
                int s = 0;
                while (s < limit) {
                    size_t vl = __riscv_vsetvl_e64m1((size_t)(limit - s));
                    vint64m1_t va = __riscv_vle64_v_i64m1((const int64_t *)(acc + s), vl);
                    __riscv_vse64_v_i64m1((int64_t *)(row + v + s), va, vl);
                    s += (int)vl;
                }
            }

            row[v] += 1;

            {
                int k = 0;
                while (k < target) {
                    size_t vl = __riscv_vsetvl_e64m1((size_t)(target - k));
                    vint64m1_t vacc = __riscv_vle64_v_i64m1((const int64_t *)(acc + k), vl);
                    vint64m1_t vrow = __riscv_vle64_v_i64m1((const int64_t *)(row + k), vl);
                    vacc = __riscv_vadd_vv_i64m1(vacc, vrow, vl);
                    __riscv_vse64_v_i64m1((int64_t *)(acc + k), vacc, vl);
                    k += (int)vl;
                }
            }
        }
    }

    ptrdiff_t stride = (ptrdiff_t)width * (ptrdiff_t)sizeof(long long);
    const long long *col = dp + target;
    size_t vlmax = __riscv_vsetvl_e64m1((size_t)n);
    vint64m1_t vsum = __riscv_vmv_v_x_i64m1(0, vlmax);

    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));
        const long long *base = col + (long long)i * (long long)width;
        vint64m1_t vcol = __riscv_vlse64_v_i64m1((const int64_t *)base, stride, vl);
        vsum = __riscv_vadd_vv_i64m1(vsum, vcol, vl);
        i += (int)vl;
    }

    vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vlmax);
    vint64m1_t vred = __riscv_vredsum_vs_i64m1_i64m1(vsum, vzero, vlmax);
    return (long long)__riscv_vmv_x_s_i64m1_i64(vred);
}
