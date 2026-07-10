/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6414
 * Dataset record id: teacher::codenet_d9ae5ffa52f24e1e_simple_seed::skeleton_first_v1
 * sample_id: codenet_d9ae5ffa52f24e1e_simple_seed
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
void calc_ratio_digit_sum_int_to_double(const int *restrict xs, double *restrict out, int n) {
    int i = 0;
    while (i < n) {
        int t = xs[i];
        int y = t;
        int res = 0;

        int d0 = t % 10; res += (t != 0) ? d0 : 0; t /= 10;
        int d1 = t % 10; res += (t != 0) ? d1 : 0; t /= 10;
        int d2 = t % 10; res += (t != 0) ? d2 : 0; t /= 10;
        int d3 = t % 10; res += (t != 0) ? d3 : 0; t /= 10;
        int d4 = t % 10; res += (t != 0) ? d4 : 0; t /= 10;
        int d5 = t % 10; res += (t != 0) ? d5 : 0; t /= 10;
        int d6 = t % 10; res += (t != 0) ? d6 : 0; t /= 10;
        int d7 = t % 10; res += (t != 0) ? d7 : 0; t /= 10;
        int d8 = t % 10; res += (t != 0) ? d8 : 0; t /= 10;
        int d9 = t % 10; res += (t != 0) ? d9 : 0;

        out[i] = (double)y / (double)res;
        ++i;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void calc_ratio_digit_sum_int_to_double(const int *restrict xs, double *restrict out, int n)
{
    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vint32m1_t vt = __riscv_vle32_v_i32m1(xs + i, vl);
        vint32m1_t vy = vt;
        vint32m1_t vres = __riscv_vmv_v_x_i32m1(0, vl);

        for (int k = 0; k < 10; ++k) {
            vint32m1_t vdig = __riscv_vrem_vx_i32m1(vt, 10, vl);
            vres = __riscv_vadd_vv_i32m1(vres, vdig, vl);
            if (k != 9) {
                vt = __riscv_vdiv_vx_i32m1(vt, 10, vl);
            }
        }

        vfloat64m2_t vyf = __riscv_vfwcvt_f_x_v_f64m2(vy, vl);
        vfloat64m2_t vrf = __riscv_vfwcvt_f_x_v_f64m2(vres, vl);
        vfloat64m2_t vout = __riscv_vfdiv_vv_f64m2(vyf, vrf, vl);
        __riscv_vse64_v_f64m2(out + i, vout, vl);

        i += (int)vl;
    }
}
