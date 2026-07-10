/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0668
 * Dataset record id: teacher::codenet_06a1e5e58221b8f8_simple_seed::grounded_direct_v1
 * sample_id: codenet_06a1e5e58221b8f8_simple_seed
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
double codenet_simple_seed_fp_v1_simple_seed(const float *restrict x, int n) {
    double cont = 0.0;
    for (int i = 1; i <= n; ++i) {
        volatile float t = x[i - 1];
        (void)t;
        cont += (double)i;
    }
    return cont / (double)n;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double codenet_simple_seed_fp_v1_simple_seed(const float *restrict x, int n)
{
    volatile float sink = 0.0f;

    if (n > 0) {
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
        vfloat32m1_t vacc = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);

        int i = 0;
        while (i < n) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
            vfloat32m1_t vx = __riscv_vle32_v_f32m1(x + i, vl);
            vacc = __riscv_vfadd_vv_f32m1(vacc, vx, vl);
            i += (int)vl;
        }

        vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
        vfloat32m1_t vred = __riscv_vfredusum_vs_f32m1_f32m1(vacc, vzero, vlmax);
        sink = __riscv_vfmv_f_s_f32m1_f32(vred);
    }

    (void)sink;

    if (n > 0) {
        return 0.5 * ((double)n + 1.0);
    }
    return 0.0 / (double)n;
}
