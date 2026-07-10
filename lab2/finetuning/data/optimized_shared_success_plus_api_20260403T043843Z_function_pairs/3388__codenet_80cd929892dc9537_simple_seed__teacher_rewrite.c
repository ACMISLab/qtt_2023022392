/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3388
 * Dataset record id: teacher::codenet_80cd929892dc9537_simple_seed::grounded_direct_v1
 * sample_id: codenet_80cd929892dc9537_simple_seed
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
long long max_window_sum(const long long *a_vec, int n, int k) {
    long long s = 0;
    long long max_s = 0;

    if (k <= 0 || k > n) return 0;

    for (int i = 0; i < k; ++i)
        s += a_vec[i];
    max_s = s;

    for (int i = k; i < n; ++i) {
        s += a_vec[i] - a_vec[i - k];
        if (s > max_s)
            max_s = s;
    }

    return max_s;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long max_window_sum(const long long *a_vec, int n, int k)
{
    if (k <= 0 || k > n) return 0;

    const int64_t *a = (const int64_t *)a_vec;
    const int window_count = n - k + 1;
    const int64_t i64_min = (-9223372036854775807LL - 1);

    size_t vlmax_init = __riscv_vsetvl_e64m1((size_t)k);
    vint64m1_t vsum_init = __riscv_vmv_v_x_i64m1(0, vlmax_init);
    for (int i = 0; i < k;) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(k - i));
        vint64m1_t v = __riscv_vle64_v_i64m1(a + i, vl);
        vsum_init = __riscv_vadd_vv_i64m1_tu(vsum_init, vsum_init, v, vl);
        i += (int)vl;
    }
    vint64m1_t vzero64 = __riscv_vmv_v_x_i64m1(0, (size_t)1);
    vint64m1_t vinit_sum = __riscv_vredsum_vs_i64m1_i64m1(vsum_init, vzero64, vlmax_init);
    long long s0 = (long long)__riscv_vmv_x_s_i64m1_i64(vinit_sum);

    if (k <= 64) {
        size_t vlmax = __riscv_vsetvl_e64m1((size_t)window_count);
        vint64m1_t vmax = __riscv_vmv_v_x_i64m1(i64_min, vlmax);

        for (int w = 0; w < window_count;) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(window_count - w));
            vint64m1_t vsum = __riscv_vmv_v_x_i64m1(0, vl);

            for (int off = 0; off < k; ++off) {
                vint64m1_t v = __riscv_vle64_v_i64m1(a + w + off, vl);
                vsum = __riscv_vadd_vv_i64m1(vsum, v, vl);
            }

            vmax = __riscv_vmax_vv_i64m1_tu(vmax, vmax, vsum, vl);
            w += (int)vl;
        }

        vint64m1_t vinit = __riscv_vmv_v_x_i64m1(i64_min, (size_t)1);
        vint64m1_t vred = __riscv_vredmax_vs_i64m1_i64m1(vmax, vinit, vlmax);
        long long max_s = (long long)__riscv_vmv_x_s_i64m1_i64(vred);
        return max_s;
    }

    long long s = s0;
    long long max_s = s0;
    for (int i = k; i < n; ++i) {
        s += (long long)a[i] - (long long)a[i - k];
        if (s > max_s) max_s = s;
    }

    return max_s;
}
