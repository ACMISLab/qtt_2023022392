/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5115
 * Dataset record id: teacher::codenet_c8d80bc741e17856_simple_seed::grounded_direct_v1
 * sample_id: codenet_c8d80bc741e17856_simple_seed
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
void calc_digit_ratio_f32(const int *restrict xs, float *restrict out, int n) {
    int i = 0;
    while (i < n) {
        int x = xs[i];
        double s = 0.0;
        int now = x;
        while (now > 0) {
            s += (double)(now % 10);
            now /= 10;
        }
        out[i] = (float)((double)x / s);
        ++i;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void calc_digit_ratio_f32(const int *restrict xs, float *restrict out, int n)
{
    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vint32m1_t vx = __riscv_vle32_v_i32m1(xs + i, vl);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vnow = __riscv_vmax_vv_i32m1(vx, vzero, vl);
        vint32m1_t vsum = vzero;

        vbool32_t m_active = __riscv_vmsne_vx_i32m1_b32(vnow, 0, vl);
        while (__riscv_vcpop_m_b32(m_active, vl) != 0) {
            vint32m1_t vrem = __riscv_vrem_vx_i32m1(vnow, 10, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, vrem, vl);
            vnow = __riscv_vdiv_vx_i32m1(vnow, 10, vl);
            m_active = __riscv_vmsne_vx_i32m1_b32(vnow, 0, vl);
        }

        vfloat64m2_t vx_d = __riscv_vfwcvt_f_x_v_f64m2(vx, vl);
        vfloat64m2_t vsum_d = __riscv_vfwcvt_f_x_v_f64m2(vsum, vl);
        vfloat64m2_t vratio_d = __riscv_vfdiv_vv_f64m2(vx_d, vsum_d, vl);
        vfloat32m1_t vout = __riscv_vfncvt_f_f_w_f32m1(vratio_d, vl);
        __riscv_vse32_v_f32m1(out + i, vout, vl);
        i += (int)vl;
    }
}
