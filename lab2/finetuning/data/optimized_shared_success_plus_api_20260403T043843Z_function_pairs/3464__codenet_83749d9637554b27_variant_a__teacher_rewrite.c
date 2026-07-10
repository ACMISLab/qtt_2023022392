/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3464
 * Dataset record id: teacher::codenet_83749d9637554b27_variant_a::grounded_direct_v1
 * sample_id: codenet_83749d9637554b27_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
int prune_and_weighted_reduce(int *a, int n, int stride, int cutoff, long long *weighted_sum) {
    if (weighted_sum) {
        *weighted_sum = 0;
    }
    if (a == 0 || n <= 0) {
        return 0;
    }
    if (stride < 1) {
        stride = 1;
    }

    long long sum = 0;
    for (int i = 0; i < n; ) {
        int v = a[i];

        if (i >= stride && v < a[i - stride]) {
            v = (v + a[i - stride]) / 2;
            a[i] = v;
        }

        if (v > cutoff) {
            for (int j = i; j < n - 1; ++j) {
                a[j] = a[j + 1];
            }
            --n;
            continue;
        }

        sum += (long long)v * (long long)((i % stride) + 1);
        ++i;
    }

    if (weighted_sum) {
        *weighted_sum = sum;
    }
    return n;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int prune_and_weighted_reduce(int *a, int n, int stride, int cutoff, long long *weighted_sum)
{
    if (weighted_sum) {
        *weighted_sum = 0;
    }
    if (a == 0 || n <= 0) {
        return 0;
    }
    if (stride < 1) {
        stride = 1;
    }

    int i = 0;
    long long contrib[n > 0 ? n : 1];

    while (i < n) {
        int v = a[i];

        if (i >= stride && v < a[i - stride]) {
            v = (v + a[i - stride]) / 2;
            a[i] = v;
        }

        if (v > cutoff) {
            int j = i;
            while (j < n - 1) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(n - 1 - j));
                vint32m1_t moved = __riscv_vle32_v_i32m1(a + j + 1, vl);
                __riscv_vse32_v_i32m1(a + j, moved, vl);
                j += (int)vl;
            }
            --n;
            continue;
        }

        contrib[i] = (long long)v * (long long)((i % stride) + 1);
        ++i;
    }

    if (weighted_sum) {
        size_t vlmax = __riscv_vsetvl_e64m1((size_t)-1);
        vint64m1_t vacc = __riscv_vmv_v_x_i64m1(0, vlmax);

        int k = 0;
        int step = (int)vlmax;
        while (k + step <= n) {
            vint64m1_t vals = __riscv_vle64_v_i64m1((const int64_t *)(contrib + k), vlmax);
            vacc = __riscv_vadd_vv_i64m1(vacc, vals, vlmax);
            k += step;
        }

        int rem = n - k;
        if (rem > 0) {
            long long tmp[vlmax];
            for (int t = 0; t < rem; ++t) {
                tmp[t] = contrib[k + t];
            }
            for (int t = rem; t < step; ++t) {
                tmp[t] = 0;
            }
            vint64m1_t vals = __riscv_vle64_v_i64m1((const int64_t *)tmp, vlmax);
            vacc = __riscv_vadd_vv_i64m1(vacc, vals, vlmax);
        }

        vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vlmax);
        vint64m1_t red = __riscv_vredsum_vs_i64m1_i64m1(vacc, vzero, vlmax);
        *weighted_sum = __riscv_vmv_x_s_i64m1_i64(red);
    }

    return n;
}
