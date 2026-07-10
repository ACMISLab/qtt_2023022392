/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0844
 * Dataset record id: teacher::codenet_13c68bd099643103_simple_seed::grounded_direct_v1
 * sample_id: codenet_13c68bd099643103_simple_seed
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
double Ave(int num, const double *restrict score) {
    double ave = 0.0;
    if (num > 0) {
        for (int i = 0; i < num; ++i) ave += score[i];
        ave /= (double)num;
    }
    return ave;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double Ave(int num, const double *restrict score)
{
    if (num <= 0) return 0.0;

    size_t vlmax = __riscv_vsetvl_e64m1((size_t)num);
    vfloat64m1_t vsum = __riscv_vfmv_v_f_f64m1(0.0, vlmax);

    for (int i = 0; i < num; ) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(num - i));
        vfloat64m1_t vx = __riscv_vle64_v_f64m1(score + i, vl);
        vsum = __riscv_vfadd_vv_f64m1(vsum, vx, vl);
        i += (int)vl;
    }

    __riscv_vsetvl_e64m1(vlmax);
    vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
    vfloat64m1_t vred = __riscv_vfredusum_vs_f64m1_f64m1(vsum, vzero, vlmax);
    double sum = 0.0;
    __riscv_vse64_v_f64m1(&sum, vred, 1);
    return sum / (double)num;
}
