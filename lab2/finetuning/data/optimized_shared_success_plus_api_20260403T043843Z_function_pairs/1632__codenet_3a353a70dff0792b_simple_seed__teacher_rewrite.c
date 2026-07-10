/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1632
 * Dataset record id: teacher::codenet_3a353a70dff0792b_simple_seed::grounded_direct_v1
 * sample_id: codenet_3a353a70dff0792b_simple_seed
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
double expectation(int num, const float *restrict in, float *restrict out, int n) {
    int sum = 0;
    for (int i = 1; i <= num; ++i) sum += i;
    double exp = (double)sum / (double)num;

    for (int i = 0; i < n; ++i) {
        out[i] = (float)((double)in[i] * exp);
    }

    return exp;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double expectation(int num, const float *restrict in, float *restrict out, int n)
{
    int sum = 0;
    for (int i = 1; i <= num; ++i) sum += i;
    double exp = (double)sum / (double)num;

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m4((size_t)(n - i));
        vfloat32m4_t vx = __riscv_vle32_v_f32m4(in + i, vl);
        vfloat64m8_t vx64 = __riscv_vfwcvt_f_f_v_f64m8(vx, vl);
        vfloat64m8_t vy64 = __riscv_vfmul_vf_f64m8(vx64, exp, vl);
        vfloat32m4_t vy = __riscv_vfncvt_f_f_w_f32m4(vy64, vl);
        __riscv_vse32_v_f32m4(out + i, vy, vl);
        i += (int)vl;
    }

    return exp;
}
