/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3352
 * Dataset record id: teacher::codenet_7fa0f34b745ddea6_simple_seed::grounded_direct_v1
 * sample_id: codenet_7fa0f34b745ddea6_simple_seed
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
double Sequence(int num, const int *restrict score, double ave) {
    double sequence = 0.0;
    for (int i = 0; i < num; ++i) {
        double d = (double)score[i] - ave;
        sequence += d * d;
    }
    return sequence;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double Sequence(int num, const int *restrict score, double ave)
{
    if (num <= 0) {
        return 0.0;
    }

    const float ave_f = (float)ave;
    size_t i = 0;
    const size_t n = (size_t)num;
    const size_t vl = __riscv_vsetvl_e32m1(n);

    vfloat32m1_t vacc = __riscv_vfmv_v_f_f32m1(0.0f, vl);
    for (; i + vl <= n; i += vl) {
        vint32m1_t vs = __riscv_vle32_v_i32m1(score + i, vl);
        vfloat32m1_t vf = __riscv_vfcvt_f_x_v_f32m1(vs, vl);
        vf = __riscv_vfadd_vf_f32m1(vf, -ave_f, vl);
        vfloat32m1_t vsq = __riscv_vfmul_vv_f32m1(vf, vf, vl);
        vacc = __riscv_vfadd_vv_f32m1(vacc, vsq, vl);
    }

    vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
    vfloat32m1_t vred = __riscv_vfredusum_vs_f32m1_f32m1(vacc, vzero, vl);

    float sum_f = 0.0f;
    __riscv_vse32_v_f32m1(&sum_f, vred, 1);

    double sequence = (double)sum_f;
    for (; i < n; ++i) {
        double d = (double)score[i] - ave;
        sequence += d * d;
    }
    return sequence;
}
