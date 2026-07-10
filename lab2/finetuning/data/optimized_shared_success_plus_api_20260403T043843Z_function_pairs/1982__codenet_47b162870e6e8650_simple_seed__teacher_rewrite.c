/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1982
 * Dataset record id: teacher::codenet_47b162870e6e8650_simple_seed::grounded_direct_v1
 * sample_id: codenet_47b162870e6e8650_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
long long max_window_diff(const long long *a, int n, int k) {
    long long ans = 0LL;
    for (int i = 1; i <= n - k; ++i) {
        long long diff = a[i + k - 1] - a[i - 1];
        if (diff > ans) ans = diff;
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long max_window_diff(const long long *a, int n, int k)
{
    long long ans = 0LL;
    int limit = n - k;
    if (limit < 1) return 0LL;

    const int64_t *ai = (const int64_t *)a;

    size_t vlmax = __riscv_vsetvl_e64m1((size_t)limit);
    vint64m1_t vmax = __riscv_vmv_v_x_i64m1(0, vlmax);

    for (int i = 0; i < limit; ) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(limit - i));
        vint64m1_t v_hi = __riscv_vle64_v_i64m1(ai + (ptrdiff_t)i + (ptrdiff_t)k, vl);
        vint64m1_t v_lo = __riscv_vle64_v_i64m1(ai + (ptrdiff_t)i, vl);
        vint64m1_t v_diff = __riscv_vsub_vv_i64m1(v_hi, v_lo, vl);
        vmax = __riscv_vmax_vv_i64m1(vmax, v_diff, vl);

        i += (int)vl;
    }

    vint64m1_t vinit = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t red = __riscv_vredmax_vs_i64m1_i64m1(vmax, vinit, vlmax);
    ans = (long long)__riscv_vmv_x_s_i64m1_i64(red);

    return ans;
}
