/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2833
 * Dataset record id: teacher::codenet_68232e16ea9ad528_simple_seed::grounded_direct_v1
 * sample_id: codenet_68232e16ea9ad528_simple_seed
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
double codenet_simple_seed_fp_v1_simple_seed(const float *restrict v, int i, int *restrict out_cnt)
{
    long double sum = 0.0L;
    for (int j = 0; j < i; ++j) {
        sum += (long double)v[j];
    }
    int cnt = 1;
    if (out_cnt) {
        *out_cnt = cnt;
    }
    if (i != 0) {
        sum /= (double)i;
    }
    return (double)sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double codenet_simple_seed_fp_v1_simple_seed(const float *restrict v, int i, int *restrict out_cnt)
{
    long double sum = 0.0L;

    if (i > 0) {
        size_t n = (size_t)i;
        size_t vlmax = __riscv_vsetvl_e32m1(n);

        vfloat32m1_t vacc = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);

        size_t idx = 0;
        while (idx < n) {
            size_t vl = __riscv_vsetvl_e32m1(n - idx);
            vfloat32m1_t vx = __riscv_vle32_v_f32m1(v + idx, vl);
            vacc = __riscv_vfadd_vv_f32m1(vacc, vx, vl);
            idx += vl;
        }

        vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
        vfloat32m1_t vsum = __riscv_vfredusum_vs_f32m1_f32m1(vacc, vzero, vlmax);
        float sumf = __riscv_vfmv_f_s_f32m1_f32(vsum);
        sum = (long double)sumf;
    }

    if (out_cnt) *out_cnt = 1;

    if (i != 0) {
        sum /= (double)i;
    }
    return (double)sum;
}
