/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5863
 * Dataset record id: teacher::codenet_f6c56384237cb6bf_simple_seed::grounded_direct_v1
 * sample_id: codenet_f6c56384237cb6bf_simple_seed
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
void get_digit_sum_ratio_f64(const long long *restrict x, double *restrict out, int n) {
    for (int i = 0; i < n; ++i) {
        long long num = x[i];
        long long den = 0;
        long long v = num;
        while (v) {
            den += v % 10;
            v /= 10;
        }
        out[i] = 1.0 * (double)num / (1.0 * (double)den);
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void get_digit_sum_ratio_f64(const long long *restrict x, double *restrict out, int n)
{
    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));

        vint64m1_t vnum = __riscv_vle64_v_i64m1((const int64_t *)(x + i), vl);
        vint64m1_t v = vnum;
        vint64m1_t vden = __riscv_vmv_v_x_i64m1(0, vl);

        for (int iter = 0; iter < 19; ++iter) {
            vint64m1_t rem = __riscv_vrem_vx_i64m1(v, 10, vl);
            vden = __riscv_vadd_vv_i64m1(vden, rem, vl);
            v = __riscv_vdiv_vx_i64m1(v, 10, vl);
        }

        vfloat64m1_t vnum_f = __riscv_vfcvt_f_x_v_f64m1(vnum, vl);
        vfloat64m1_t vden_f = __riscv_vfcvt_f_x_v_f64m1(vden, vl);
        vfloat64m1_t vout = __riscv_vfdiv_vv_f64m1(vnum_f, vden_f, vl);
        __riscv_vse64_v_f64m1(out + i, vout, vl);

        i += (int)vl;
    }
}
