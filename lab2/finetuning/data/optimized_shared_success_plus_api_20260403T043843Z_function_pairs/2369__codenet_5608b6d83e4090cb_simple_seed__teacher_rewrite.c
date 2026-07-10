/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2369
 * Dataset record id: teacher::codenet_5608b6d83e4090cb_simple_seed::grounded_direct_v1
 * sample_id: codenet_5608b6d83e4090cb_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
 * profile_bucket: mat2d_fp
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
int codenet_simple_seed_fp_v1(double *restrict h, int n, int A, int B, int c) {
    for (int i = 0; i < n; ++i) {
        h[i] -= (double)B * (double)c;
    }

    const double denom = (double)(A - B);
    if (denom <= 0.0) return 0;

    int cnt = 0;
    for (int i = 0; i < n; ++i) {
        const double hi = h[i];
        const double x = hi / denom;
        int q = (int)x;
        q += ((double)q < x);
        cnt += (hi > 0.0) ? q : 0;
    }

    return (cnt <= c) ? 1 : 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int codenet_simple_seed_fp_v1(double *restrict h, int n, int A, int B, int c) {
    const double sub = (double)B * (double)c;
    if (n > 0) {
        const double neg_sub = -sub;
        const size_t n_sz = (size_t)n;

        size_t i = 0;
        while (i < n_sz) {
            size_t vl = __riscv_vsetvl_e64m1(n_sz - i);
            vfloat64m1_t vh = __riscv_vle64_v_f64m1(h + i, vl);
            vh = __riscv_vfadd_vf_f64m1(vh, neg_sub, vl);
            __riscv_vse64_v_f64m1(h + i, vh, vl);
            i += vl;
        }
    }

    const double denom = (double)(A - B);
    if (denom <= 0.0) {
        return 0;
    }

    long long cnt = 0;
    if (n > 0) {
        const size_t n_sz = (size_t)n;
        size_t vlmax = __riscv_vsetvl_e64m1(n_sz);
        vint64m1_t vsum = __riscv_vmv_v_x_i64m1(0, vlmax);

        size_t i = 0;
        while (i < n_sz) {
            size_t vl = __riscv_vsetvl_e64m1(n_sz - i);
            vfloat64m1_t vhi = __riscv_vle64_v_f64m1(h + i, vl);
            vbool64_t mpos = __riscv_vmfgt_vf_f64m1_b64(vhi, 0.0, vl);

            vfloat64m1_t vx = __riscv_vfdiv_vf_f64m1(vhi, denom, vl);
            vint64m1_t vq = __riscv_vfcvt_rtz_x_f_v_i64m1(vx, vl);
            vfloat64m1_t vq_d = __riscv_vfcvt_f_x_v_f64m1(vq, vl);

            vbool64_t mlt = __riscv_vmflt_vv_f64m1_b64(vq_d, vx, vl);
            vint64m1_t vinc = __riscv_vmerge_vxm_i64m1(__riscv_vmv_v_x_i64m1(1, vl), 0, mlt, vl);
            vq = __riscv_vadd_vv_i64m1(vq, vinc, vl);

            vint64m1_t vq_pos = __riscv_vmerge_vxm_i64m1(vq, 0, mpos, vl);
            vsum = __riscv_vadd_vv_i64m1(vsum, vq_pos, vl);

            i += vl;
        }

        vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vlmax);
        vint64m1_t vred = __riscv_vredsum_vs_i64m1_i64m1(vsum, vzero, vlmax);
        cnt = (long long)__riscv_vmv_x_s_i64m1_i64(vred);
    }

    return (cnt <= (long long)c) ? 1 : 0;
}
