/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5144
 * Dataset record id: teacher::codenet_cb23064447bd9a81_simple_seed::grounded_direct_v1
 * sample_id: codenet_cb23064447bd9a81_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
void simple_seed_fp_v1_retry_v1(const double *in, double *out, int n) {
    extern double sqrt(double);
    extern double fmod(double, double);
    for (int idx = 0; idx < n; ++idx) {
        double num = in[idx];
        double mag = num < 0.0 ? -num : num;
        double sqrtNum = sqrt(mag);
        double acc = num;
        for (int d = 3; d <= 15; d += 2) {
            double rem = fmod(num, (double)d);
            acc += rem / (1.0 + sqrtNum);
        }
        out[idx] = acc;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_seed_fp_v1_retry_v1(const double *in, double *out, int n)
{
    for (int i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));

        vfloat64m1_t vnum = __riscv_vle64_v_f64m1(in + i, vl);
        vfloat64m1_t vmag = __riscv_vfabs_v_f64m1(vnum, vl);
        vfloat64m1_t vsqrt = __riscv_vfsqrt_v_f64m1(vmag, vl);
        vfloat64m1_t vden = __riscv_vfadd_vf_f64m1(vsqrt, 1.0, vl);

        vfloat64m1_t vacc = vnum;
        for (int d = 3; d <= 15; d += 2) {
            const double dd = (double)d;
            vfloat64m1_t vq = __riscv_vfdiv_vf_f64m1(vnum, dd, vl);
            vint64m1_t vqi = __riscv_vfcvt_rtz_x_f_v_i64m1(vq, vl);
            vfloat64m1_t vqf = __riscv_vfcvt_f_x_v_f64m1(vqi, vl);
            vfloat64m1_t vprod = __riscv_vfmul_vf_f64m1(vqf, dd, vl);
            vfloat64m1_t vrem = __riscv_vfsub_vv_f64m1(vnum, vprod, vl);

            vfloat64m1_t vterm = __riscv_vfdiv_vv_f64m1(vrem, vden, vl);
            vacc = __riscv_vfadd_vv_f64m1(vacc, vterm, vl);
        }

        __riscv_vse64_v_f64m1(out + i, vacc, vl);
        i += (int)vl;
    }
}
