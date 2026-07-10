/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5152
 * Dataset record id: teacher::codenet_cb882d33a5c8c8ad_simple_seed::grounded_direct_v1
 * sample_id: codenet_cb882d33a5c8c8ad_simple_seed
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
void rvv_seed_digitsum_div_f64(double *restrict out, const double *restrict in, int n) {
    int i = 0;
    while (i < n) {
        long long a = (long long)in[i];
        long long t = a;
        int sum = 0;

        for (int k = 0; k < 19; ++k) {
            int alive = (t > 0);
            sum += (int)(t % 10) * alive;
            t /= 10;
        }

        out[i] = (double)a / (double)sum;
        ++i;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void rvv_seed_digitsum_div_f64(double *restrict out, const double *restrict in, int n)
{
    if (n <= 0) {
        return;
    }
    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));

        vfloat64m1_t vin = __riscv_vle64_v_f64m1(in + i, vl);
        vint64m1_t va_i64 = __riscv_vfcvt_rtz_x_f_v_i64m1(vin, vl);

        vint64m1_t vt = __riscv_vmax_vx_i64m1(va_i64, 0, vl);
        vint64m1_t vsum_i64 = __riscv_vmv_v_x_i64m1(0, vl);

        for (int k = 0; k < 19; ++k) {
            vint64m1_t vdig = __riscv_vrem_vx_i64m1(vt, 10, vl);
            vsum_i64 = __riscv_vadd_vv_i64m1(vsum_i64, vdig, vl);
            vt = __riscv_vdiv_vx_i64m1(vt, 10, vl);
        }

        vfloat64m1_t va_f64 = __riscv_vfcvt_f_x_v_f64m1(va_i64, vl);
        vfloat64m1_t vsum_f64 = __riscv_vfcvt_f_x_v_f64m1(vsum_i64, vl);
        vfloat64m1_t vout = __riscv_vfdiv_vv_f64m1(va_f64, vsum_f64, vl);

        __riscv_vse64_v_f64m1(out + i, vout, vl);
        i += (int)vl;
    }
}
