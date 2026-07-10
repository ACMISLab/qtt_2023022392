/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1304
 * Dataset record id: teacher::codenet_2e7be44bbb8c4c04_simple_seed::grounded_direct_v1
 * sample_id: codenet_2e7be44bbb8c4c04_simple_seed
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
double dist2(int n, const float *restrict a, const float *restrict b) {
    double sum = 0.0;
    for (int i = 0; i < n; ++i) {
        double diff = (double)a[i] - (double)b[i];
        sum += diff * diff;
    }
    return __builtin_sqrt(sum);
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double dist2(int n, const float *restrict a, const float *restrict b)
{
    if (n <= 0) {
        return 0.0;
    }

    const size_t vlmax = __riscv_vsetvl_e64m2((size_t)n);
    vfloat64m2_t vacc = __riscv_vfmv_v_f_f64m2(0.0, vlmax);

    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e64m2((size_t)(n - i));

        vfloat32m1_t va32 = __riscv_vle32_v_f32m1(a + i, vl);
        vfloat32m1_t vb32 = __riscv_vle32_v_f32m1(b + i, vl);

        vfloat64m2_t va64 = __riscv_vfwcvt_f_f_v_f64m2(va32, vl);
        vfloat64m2_t vb64 = __riscv_vfwcvt_f_f_v_f64m2(vb32, vl);
        vfloat64m2_t vdiff = __riscv_vfsub_vv_f64m2(va64, vb64, vl);
        vfloat64m2_t vsq = __riscv_vfmul_vv_f64m2(vdiff, vdiff, vl);
        vacc = __riscv_vfadd_vv_f64m2(vacc, vsq, vl);

        i += (int)vl;
    }

    vfloat64m1_t red = __riscv_vfredusum_vs_f64m2_f64m1(vacc, __riscv_vfmv_v_f_f64m1(0.0, 1), vlmax);
    double sum = __riscv_vfmv_f_s_f64m1_f64(red);
    return __builtin_sqrt(sum);
}
