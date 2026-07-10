/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2283
 * Dataset record id: teacher::codenet_5295bee0cb844419_simple_seed::grounded_direct_v1
 * sample_id: codenet_5295bee0cb844419_simple_seed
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
void rvv_seed_digit_ratio_f64(const double *restrict in, double *restrict out, int n) {
    for (int i = 0; i < n; ++i) {
        long long t = (long long)in[i];
        long long x = t;
        int sum = 0;

        for (int k = 0; k < 19; ++k) {
            int active = (x != 0);
            sum += (int)(x % 10) * active;
            x = active ? (x / 10) : 0;
        }

        out[i] = (double)t / (double)sum;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void rvv_seed_digit_ratio_f64(const double *restrict in, double *restrict out, int n)
{
    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));
        vfloat64m1_t vin = __riscv_vle64_v_f64m1(in + i, vl);

        vint64m1_t vt = __riscv_vfcvt_rtz_x_f_v_i64m1(vin, vl);
        vint64m1_t vx = vt;
        vint64m1_t vsum = __riscv_vmv_v_x_i64m1(0, vl);

        for (int k = 0; k < 19; ++k) {
            vint64m1_t vdigit = __riscv_vrem_vx_i64m1(vx, (long long)10, vl);
            vsum = __riscv_vadd_vv_i64m1(vsum, vdigit, vl);
            vx = __riscv_vdiv_vx_i64m1(vx, (long long)10, vl);
        }

        vfloat64m1_t vt_f = __riscv_vfcvt_f_x_v_f64m1(vt, vl);
        vfloat64m1_t vsum_f = __riscv_vfcvt_f_x_v_f64m1(vsum, vl);
        vfloat64m1_t vout = __riscv_vfdiv_vv_f64m1(vt_f, vsum_f, vl);

        __riscv_vse64_v_f64m1(out + i, vout, vl);
        i += (int)vl;
    }
}
