/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5388
 * Dataset record id: teacher::codenet_d636170e4aebcad6_simple_seed::grounded_direct_v1
 * sample_id: codenet_d636170e4aebcad6_simple_seed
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
void rvv_seed_digit_ratio_fp(const int *restrict k_in, double *restrict out, int n) {
    int i = 0;
    while (i < n) {
        int k = k_in[i];
        double t = (double)k;
        int kk = (k > 0) ? k : 0;
        int s = 0;

        s += kk % 10; kk /= 10;
        s += kk % 10; kk /= 10;
        s += kk % 10; kk /= 10;
        s += kk % 10; kk /= 10;
        s += kk % 10; kk /= 10;
        s += kk % 10; kk /= 10;
        s += kk % 10; kk /= 10;
        s += kk % 10; kk /= 10;
        s += kk % 10; kk /= 10;
        s += kk % 10;

        out[i] = t / (double)s;
        ++i;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void rvv_seed_digit_ratio_fp(const int *restrict k_in, double *restrict out, int n)
{
    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vint32m1_t vk = __riscv_vle32_v_i32m1((const int32_t *)(k_in + i), vl);
        vint32m1_t vkk_i32 = __riscv_vmax_vx_i32m1(vk, 0, vl);
        vuint32m1_t x = __riscv_vreinterpret_v_i32m1_u32m1(vkk_i32);

        vint32m1_t vs = __riscv_vmv_v_x_i32m1(0, vl);
        for (int iter = 0; iter < 10; ++iter) {
            vuint32m1_t digit = __riscv_vremu_vx_u32m1(x, 10u, vl);
            x = __riscv_vdivu_vx_u32m1(x, 10u, vl);
            vint32m1_t dd = __riscv_vreinterpret_v_u32m1_i32m1(digit);
            vs = __riscv_vadd_vv_i32m1(vs, dd, vl);
        }

        vint64m2_t vk64 = __riscv_vsext_vf2_i64m2(vk, vl);
        vint64m2_t vs64 = __riscv_vsext_vf2_i64m2(vs, vl);
        vfloat64m2_t vk_d = __riscv_vfcvt_f_x_v_f64m2(vk64, vl);
        vfloat64m2_t vs_d = __riscv_vfcvt_f_x_v_f64m2(vs64, vl);
        vfloat64m2_t vout = __riscv_vfdiv_vv_f64m2(vk_d, vs_d, vl);
        __riscv_vse64_v_f64m2(out + i, vout, vl);

        i += (int)vl;
    }
}
