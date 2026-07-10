/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4002
 * Dataset record id: teacher::codenet_9a21bff94ce57692_simple_seed::grounded_direct_v1
 * sample_id: codenet_9a21bff94ce57692_simple_seed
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
void codenet_simple_seed_fp_v1(const double *restrict v,
                               const double *restrict t,
                               int n,
                               double cur,
                               double *restrict inc_out,
                               double *restrict dec_out) {
    for (int i = 0; i < n; i++) {
        double out = v[i];
        double dt = 0.0;

        for (int j = i + 1; j <= n; j++) {
            double cand = v[j] + dt;
            out = (out < cand) ? out : cand;
            dt += t[j];
        }

        double a = v[i] - cur;
        double b = t[i];
        double c = (out + t[i] - cur) * 0.5;
        double inc = (a < b) ? a : b;
        inc = (inc < c) ? inc : c;

        double tmp = cur + inc - out;
        double dec = (tmp > 0.0) ? tmp : 0.0;

        inc_out[i] = inc;
        dec_out[i] = dec;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void codenet_simple_seed_fp_v1(const double *restrict v, const double *restrict t, int n, double cur, double *restrict inc_out, double *restrict dec_out)
{
    if (n <= 0) return;

    for (int i = 0; i < n; i++) {
        double out = v[i];
        double dt = 0.0;

        size_t vlmax = __riscv_vsetvl_e64m1((size_t)(n - i));
        vfloat64m1_t vmin = __riscv_vfmv_v_f_f64m1(out, vlmax);

        for (int j = i + 1; j <= n; ) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(n - j + 1));

            vfloat64m1_t vv = __riscv_vle64_v_f64m1(v + j, vl);

            double dtbuf[vl];
            for (size_t k = 0; k < vl; k++) {
                dtbuf[k] = dt;
                dt += t[j + (int)k];
            }

            vfloat64m1_t vdt = __riscv_vle64_v_f64m1(dtbuf, vl);
            vfloat64m1_t vcand = __riscv_vfadd_vv_f64m1(vv, vdt, vl);

            vmin = __riscv_vfmin_vv_f64m1_tu(vmin, vmin, vcand, vl);

            j += (int)vl;
        }

        vlmax = __riscv_vsetvl_e64m1(vlmax);
        vfloat64m1_t vinf = __riscv_vfmv_v_f_f64m1(__builtin_huge_val(), vlmax);
        vfloat64m1_t vred = __riscv_vfredmin_vs_f64m1_f64m1(vmin, vinf, vlmax);
        out = __riscv_vfmv_f_s_f64m1_f64(vred);

        double a = v[i] - cur;
        double b = t[i];
        double c = (out + t[i] - cur) * 0.5;
        double inc = (a < b) ? a : b;
        inc = (inc < c) ? inc : c;

        double tmp = cur + inc - out;
        double dec = (tmp > 0.0) ? tmp : 0.0;

        inc_out[i] = inc;
        dec_out[i] = dec;
    }
}
