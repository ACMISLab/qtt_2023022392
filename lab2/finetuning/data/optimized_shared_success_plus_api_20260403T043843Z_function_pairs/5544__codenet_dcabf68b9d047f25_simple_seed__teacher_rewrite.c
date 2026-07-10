/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5544
 * Dataset record id: teacher::codenet_dcabf68b9d047f25_simple_seed::grounded_direct_v1
 * sample_id: codenet_dcabf68b9d047f25_simple_seed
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
void snuke_ratio_f64(long long n, const long long *restrict x, double *restrict out) {
    for (long long i = 0; i < n; ++i) {
        long long Z = x[i];
        double Y = 0.0;
        while (Z) {
            Y += (double)(Z % 10);
            Z /= 10;
        }
        out[i] = (double)x[i] / Y;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void snuke_ratio_f64(long long n, const long long *restrict x, double *restrict out)
{
    for (long long i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));
        vint64m1_t vx_i = __riscv_vle64_v_i64m1((const int64_t *)(x + i), vl);
        vint64m1_t vz = vx_i;
        vint64m1_t vysum = __riscv_vmv_v_x_i64m1(0, vl);

        for (int iter = 0; iter < 19; ++iter) {
            vint64m1_t vrem = __riscv_vrem_vx_i64m1(vz, 10, vl);
            vysum = __riscv_vadd_vv_i64m1(vysum, vrem, vl);
            vz = __riscv_vdiv_vx_i64m1(vz, 10, vl);
        }

        vfloat64m1_t vx_f = __riscv_vfcvt_f_x_v_f64m1(vx_i, vl);
        vfloat64m1_t vy = __riscv_vfcvt_f_x_v_f64m1(vysum, vl);
        vfloat64m1_t vout = __riscv_vfdiv_vv_f64m1(vx_f, vy, vl);
        __riscv_vse64_v_f64m1(out + i, vout, vl);

        i += (long long)vl;
    }
}
