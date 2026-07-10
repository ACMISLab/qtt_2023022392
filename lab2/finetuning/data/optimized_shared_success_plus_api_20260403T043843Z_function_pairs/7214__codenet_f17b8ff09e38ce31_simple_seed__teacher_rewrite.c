/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7214
 * Dataset record id: teacher::codenet_f17b8ff09e38ce31_simple_seed::skeleton_first_v1
 * sample_id: codenet_f17b8ff09e38ce31_simple_seed
 * split: val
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
void codenet_simple_seed_fp_v1_simple_seed(const double *restrict in, double *restrict out, int n) {
    for (int i = 0; i < n; ++i) {
        long long x = (long long)in[i];
        long long y = x;
        int res = 0;

        int k = 0;
        while (k < 19) {
            res += (int)(x % 10);
            x /= 10;
            ++k;
        }

        out[i] = (double)y / (res * 1.0);
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void codenet_simple_seed_fp_v1_simple_seed(const double *restrict in, double *restrict out, int n)
{
    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));

        vfloat64m1_t vin = __riscv_vle64_v_f64m1(in + i, vl);
        vint64m1_t x = __riscv_vfcvt_rtz_x_f_v_i64m1(vin, vl);
        vint64m1_t y = x;

        vint64m1_t res = __riscv_vmv_v_x_i64m1(0LL, vl);
        for (int k = 0; k < 19; ++k) {
            vint64m1_t rem = __riscv_vrem_vx_i64m1(x, 10LL, vl);
            res = __riscv_vadd_vv_i64m1(res, rem, vl);
            x = __riscv_vdiv_vx_i64m1(x, 10LL, vl);
        }

        vfloat64m1_t vy = __riscv_vfcvt_f_x_v_f64m1(y, vl);
        vfloat64m1_t vres = __riscv_vfcvt_f_x_v_f64m1(res, vl);
        vfloat64m1_t vout = __riscv_vfdiv_vv_f64m1(vy, vres, vl);

        __riscv_vse64_v_f64m1(out + i, vout, vl);
        i += (int)vl;
    }
}
