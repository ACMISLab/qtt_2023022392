/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4371
 * Dataset record id: teacher::codenet_a858b641ac2c5ffc_simple_seed::grounded_direct_v1
 * sample_id: codenet_a858b641ac2c5ffc_simple_seed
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
void calc(const double *restrict in, double *restrict out, int n) {
    int i = 0;
    while (i < n) {
        long long x = (long long)in[i];
        long long y = 10, len = 1, sum = 0, res = x;

        while (y <= x) {
            y *= 10;
            len++;
        }
        while (len--) {
            y /= 10;
            long long digit = res / y;
            sum += digit;
            res -= digit * y;
        }

        out[i] = (double)sum;
        i++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void calc(const double *restrict in, double *restrict out, int n)
{
    if (n <= 0) {
        return;
    }

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));

        vfloat64m1_t vin = __riscv_vle64_v_f64m1(in + i, vl);
        vint64m1_t vx = __riscv_vfcvt_rtz_x_f_v_i64m1(vin, vl);

        vint64m1_t vres = vx;
        vint64m1_t vsum = __riscv_vmv_v_x_i64m1(0, vl);
        vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vl);

        for (int iter = 0; iter < 19; ++iter) {
            vbool64_t m_ge10 = __riscv_vmsge_vx_i64m1_b64(vres, 10, vl);
            vint64m1_t vdigit = __riscv_vrem_vx_i64m1(vres, 10, vl);
            vdigit = __riscv_vmerge_vvm_i64m1(vzero, vdigit, m_ge10, vl);
            vsum = __riscv_vadd_vv_i64m1(vsum, vdigit, vl);

            vint64m1_t vq = __riscv_vdiv_vx_i64m1(vres, 10, vl);
            vres = __riscv_vmerge_vvm_i64m1(vres, vq, m_ge10, vl);
        }

        vsum = __riscv_vadd_vv_i64m1(vsum, vres, vl);

        vfloat64m1_t vout = __riscv_vfcvt_f_x_v_f64m1(vsum, vl);
        __riscv_vse64_v_f64m1(out + i, vout, vl);

        i += (int)vl;
    }
}
