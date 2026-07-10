/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2970
 * Dataset record id: teacher::codenet_6d9cf97999ea5fb6_simple_seed::grounded_direct_v1
 * sample_id: codenet_6d9cf97999ea5fb6_simple_seed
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
void codenet_simple_seed_fp_v1(double *restrict lim,
                              const float *restrict v,
                              const int *restrict t,
                              int n)
{
    if (n <= 0) return;

    int nowt = 0;
    double nowv = (double)v[0];

    for (int i = 0; i < n; ++i) {
        double base_nowv = nowv;

        for (int j = 1; j <= nowt; ++j) {
            int idx = nowt - j;
            double val = base_nowv + 0.5 * (double)(j - 1);
            double cur = lim[idx];
            lim[idx] = (cur < val) ? cur : val;
        }

        nowv = base_nowv + 0.5 * (double)nowt;

        int dt = t[i] * 2;
        int end = nowt + dt;
        double vi = (double)v[i];

        for (int j = nowt; j <= end; ++j) {
            double cur = lim[j];
            lim[j] = (cur < vi) ? cur : vi;
        }

        nowt = end;
        nowv = vi;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void codenet_simple_seed_fp_v1(double *restrict lim, const float *restrict v, const int *restrict t, int n)
{
    if (n <= 0) return;

    int nowt = 0;
    double nowv = (double)v[0];

    for (int i = 0; i < n; ++i) {
        double base_nowv = nowv;

        if (nowt > 0) {
            double cst = base_nowv + 0.5 * (double)(nowt - 1);
            int idx = 0;
            while (idx < nowt) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)(nowt - idx));
                vuint64m1_t vj = __riscv_vid_v_u64m1(vl);
                vj = __riscv_vadd_vx_u64m1(vj, (unsigned long)idx, vl);
                vfloat64m1_t vjf = __riscv_vfcvt_f_xu_v_f64m1(vj, vl);
                vfloat64m1_t vscaled = __riscv_vfmul_vf_f64m1(vjf, 0.5, vl);
                vfloat64m1_t vconst = __riscv_vfmv_v_f_f64m1(cst, vl);
                vfloat64m1_t vval = __riscv_vfsub_vv_f64m1(vconst, vscaled, vl);

                vfloat64m1_t vcur = __riscv_vle64_v_f64m1(lim + idx, vl);
                vfloat64m1_t vout = __riscv_vfmin_vv_f64m1(vcur, vval, vl);
                __riscv_vse64_v_f64m1(lim + idx, vout, vl);
                idx += (int)vl;
            }
        }

        nowv = base_nowv + 0.5 * (double)nowt;

        int dt = t[i] * 2;
        int end = nowt + dt;
        double vi = (double)v[i];

        if (end >= nowt) {
            int j = nowt;
            while (j <= end) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)(end - j + 1));
                vfloat64m1_t vcur = __riscv_vle64_v_f64m1(lim + j, vl);
                vfloat64m1_t vvi = __riscv_vfmv_v_f_f64m1(vi, vl);
                vfloat64m1_t vout = __riscv_vfmin_vv_f64m1(vcur, vvi, vl);
                __riscv_vse64_v_f64m1(lim + j, vout, vl);
                j += (int)vl;
            }
        }

        nowt = end;
        nowv = vi;
    }
}
