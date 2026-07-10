/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7113
 * Dataset record id: teacher::codenet_d409c7dbd8d59cb6_simple_seed::grounded_direct_v1
 * sample_id: codenet_d409c7dbd8d59cb6_simple_seed
 * split: val
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
 * profile_bucket: vec1d_fp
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
double codenet_simple_seed_fp_v1_simple_seed(double *restrict v, int n)
{
    if (n <= 0) return 0.0;

    for (int i = 1; i < n; ++i) {
        double key = v[i];
        int j = i - 1;
        while (j >= 0 && v[j] > key) {
            v[j + 1] = v[j];
            --j;
        }
        v[j + 1] = key;
    }

    double ans = v[0];
    for (int i = 1; i < n; ++i) {
        ans = 0.5 * (ans + v[i]);
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double codenet_simple_seed_fp_v1_simple_seed(double *restrict v, int n)
{
    if (n <= 0) return 0.0;

    uint64_t *wv = (uint64_t *)(void *)v;

    for (int i = 1; i < n; ++i) {
        double key = v[i];
        int j = i - 1;
        while (j >= 0 && v[j] > key) {
            --j;
        }
        int p = j + 1;
        int shift_count = i - p;
        if (shift_count > 0) {
            uint64_t *src = wv + (size_t)p;
            uint64_t *dst = src + 1;
            size_t remaining = (size_t)shift_count;
            while (remaining) {
                size_t vl = __riscv_vsetvl_e64m1(remaining);
                size_t off = remaining - vl;
                vuint64m1_t t = __riscv_vle64_v_u64m1((const uint64_t *)(src + off), vl);
                __riscv_vse64_v_u64m1((uint64_t *)(dst + off), t, vl);
                remaining = off;
            }
        }
        v[p] = key;
    }

    double ans = v[0];
    for (int i = 1; i < n; ++i) {
        ans = 0.5 * (ans + v[i]);
    }
    return ans;
}
