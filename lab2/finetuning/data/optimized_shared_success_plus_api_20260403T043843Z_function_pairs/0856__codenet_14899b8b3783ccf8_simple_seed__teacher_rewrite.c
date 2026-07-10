/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0856
 * Dataset record id: teacher::codenet_14899b8b3783ccf8_simple_seed::grounded_direct_v1
 * sample_id: codenet_14899b8b3783ccf8_simple_seed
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
double sum(const float *restrict b, int n) {
    double s = 0.0;
    for (int i = 0; i < n; ++i) {
        s += (double)b[i];
    }
    return s;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double sum(const float *restrict b, int n)
{
    if (n <= 0) {
        return 0.0;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vfloat32m1_t vsum = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);

    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vfloat32m1_t vx = __riscv_vle32_v_f32m1(b + i, vl);
        vsum = __riscv_vfadd_vv_f32m1(vsum, vx, vl);
        i += (int)vl;
    }

    vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
    vfloat32m1_t vres = __riscv_vfredusum_vs_f32m1_f32m1(vsum, vzero, vlmax);

    float tmp = 0.0f;
    __riscv_vse32_v_f32m1(&tmp, vres, 1);
    return (double)tmp;
}
