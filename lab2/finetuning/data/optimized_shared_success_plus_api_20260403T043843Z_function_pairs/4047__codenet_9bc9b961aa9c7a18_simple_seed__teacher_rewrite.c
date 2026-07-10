/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4047
 * Dataset record id: teacher::codenet_9bc9b961aa9c7a18_simple_seed::grounded_direct_v1
 * sample_id: codenet_9bc9b961aa9c7a18_simple_seed
 * split: train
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
double binary_search(const float *restrict a, int n, double ok, double ng) {
    const double EPS = 1e-8;

    if (n <= 0) return ok;

    float maxv = a[0];
    for (int i = 1; i < n; ++i) {
        float v = a[i];
        maxv = (v > maxv) ? v : maxv;
    }

    while (1) {
        double diff = ok - ng;
        diff = (diff < 0.0) ? -diff : diff;
        if (diff <= EPS) break;

        double mid = (ok + ng) * 0.5;
        int is_ok = (mid >= (double)maxv);
        ok = is_ok ? mid : ok;
        ng = is_ok ? ng : mid;
    }

    return ok;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double binary_search(const float *restrict a, int n, double ok, double ng)
{
    const double EPS = 1e-8;

    if (n <= 0) return ok;

    float maxv = a[0];

    if (maxv != maxv) {
        return ok;
    }

    if (n > 1) {
        size_t vl = __riscv_vsetvlmax_e32m1();
        int vl_i = (int)vl;
        vfloat32m1_t vmax = __riscv_vfmv_v_f_f32m1(maxv, vl);

        int i = 1;
        for (; i + vl_i <= n; i += vl_i) {
            vfloat32m1_t vx = __riscv_vle32_v_f32m1(a + i, vl);
            vmax = __riscv_vfmax_vv_f32m1(vmax, vx, vl);
        }

        vfloat32m1_t vinit = __riscv_vfmv_v_f_f32m1(maxv, vl);
        vfloat32m1_t vred = __riscv_vfredmax_vs_f32m1_f32m1(vmax, vinit, vl);
        maxv = __riscv_vfmv_f_s_f32m1_f32(vred);

        for (; i < n; ++i) {
            float v = a[i];
            maxv = (v > maxv) ? v : maxv;
        }
    }

    while (1) {
        double diff = ok - ng;
        diff = (diff < 0.0) ? -diff : diff;
        if (diff <= EPS) break;

        double mid = (ok + ng) * 0.5;
        int is_ok = (mid >= (double)maxv);
        ok = is_ok ? mid : ok;
        ng = is_ok ? ng : mid;
    }

    return ok;
}
