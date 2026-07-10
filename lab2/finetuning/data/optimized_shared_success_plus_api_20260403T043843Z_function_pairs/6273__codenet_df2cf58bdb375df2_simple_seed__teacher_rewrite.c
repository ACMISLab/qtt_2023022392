/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6273
 * Dataset record id: teacher::codenet_df2cf58bdb375df2_simple_seed::whitelist_strict_v1
 * sample_id: codenet_df2cf58bdb375df2_simple_seed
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
void root_fp_batch(const double *restrict x, long long *restrict y, int n) {
    double pow(double, double);

    for (int i = 0; i < n; ++i) {
        long long nn = (long long)x[i];
        long long ret = (long long)pow((double)nn, 0.5);

        while (ret * ret > nn) ret--;
        while ((ret + 1) * (ret + 1) <= nn) ret++;

        y[i] = ret;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void root_fp_batch(const double *restrict x, long long *restrict y, int n) {
    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));

        vfloat64m1_t vx = __riscv_vle64_v_f64m1(x + i, vl);
        vint64m1_t vnn = __riscv_vfcvt_x_f_v_i64m1(vx, vl);
        vnn = __riscv_vmax_vx_i64m1(vnn, 0, vl);

        vfloat64m1_t vnn_f = __riscv_vfcvt_f_x_v_f64m1(vnn, vl);
        vfloat64m1_t vs = __riscv_vfsqrt_v_f64m1(vnn_f, vl);

        vuint64m1_t vret = __riscv_vfcvt_xu_f_v_u64m1(vs, vl);
        vuint64m1_t vnn_u = __riscv_vreinterpret_v_i64m1_u64m1(vnn);

        vuint64m1_t vsq = __riscv_vmul_vv_u64m1(vret, vret, vl);
        for (;;) {
            vbool64_t mgt = __riscv_vmsgtu_vv_u64m1_b64(vsq, vnn_u, vl);
            if (__riscv_vfirst_m_b64(mgt, vl) < 0) {
                break;
            }
            vuint64m1_t vret_dec = __riscv_vsub_vx_u64m1(vret, 1, vl);
            vret = __riscv_vmerge_vvm_u64m1(vret, vret_dec, mgt, vl);
            vsq = __riscv_vmul_vv_u64m1(vret, vret, vl);
        }

        for (;;) {
            vuint64m1_t vp1 = __riscv_vadd_vx_u64m1(vret, 1, vl);
            vuint64m1_t vsq1 = __riscv_vmul_vv_u64m1(vp1, vp1, vl);
            vbool64_t mle = __riscv_vmsleu_vv_u64m1_b64(vsq1, vnn_u, vl);
            if (__riscv_vfirst_m_b64(mle, vl) < 0) {
                break;
            }
            vret = __riscv_vmerge_vvm_u64m1(vret, vp1, mle, vl);
        }

        __riscv_vse64_v_i64m1((long *)(y + i), __riscv_vreinterpret_v_u64m1_i64m1(vret), vl);
        i += (int)vl;
    }
}
