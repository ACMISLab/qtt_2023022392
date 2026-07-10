/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1907
 * Dataset record id: teacher::codenet_44408a808c4abcf9_simple_seed::grounded_direct_v1
 * sample_id: codenet_44408a808c4abcf9_simple_seed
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
double dist4(int n, const float *restrict a, const float *restrict b) {
    double sum = 0.0;
    for (int i = 0; i < n; ++i) {
        double d = (double)a[i] - (double)b[i];
        d = (d < 0.0) ? -d : d;
        sum = (sum < d) ? d : sum;
    }
    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double dist4(int n, const float *restrict a, const float *restrict b)
{
    if (n <= 0) {
        return 0.0;
    }

    size_t i = 0;
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vfloat64m2_t v_max = __riscv_vfmv_v_f_f64m2(0.0, vlmax);

    while (i < (size_t)n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)n - i);

        vfloat32m1_t va = __riscv_vle32_v_f32m1(a + i, vl);
        vfloat32m1_t vb = __riscv_vle32_v_f32m1(b + i, vl);

        vfloat64m2_t v_diff = __riscv_vfwsub_vv_f64m2(va, vb, vl);
        vfloat64m2_t v_abs = __riscv_vfabs_v_f64m2(v_diff, vl);
        v_max = __riscv_vfmax_vv_f64m2(v_max, v_abs, vl);

        i += vl;
    }

    vfloat64m1_t v_zero = __riscv_vfmv_v_f_f64m1(0.0, 1);
    vfloat64m1_t v_red = __riscv_vfredmax_vs_f64m2_f64m1(v_max, v_zero, vlmax);
    double out = 0.0;
    __riscv_vse64_v_f64m1(&out, v_red, 1);
    return out;
}
