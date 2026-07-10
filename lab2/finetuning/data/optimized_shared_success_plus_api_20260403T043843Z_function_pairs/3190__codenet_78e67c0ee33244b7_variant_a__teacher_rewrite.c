/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3190
 * Dataset record id: teacher::codenet_78e67c0ee33244b7_variant_a::grounded_direct_v1
 * sample_id: codenet_78e67c0ee33244b7_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
double reduce_strided_cross_penalty(const double *x, const double *y, int count, int stride, double clip) {
    double acc = 0.0;
    if (count <= 1 || stride <= 0) {
        return 0.0;
    }

    for (int i = 0; i < count; ++i) {
        int cur = i * stride;
        int nxt = ((i + 1) % count) * stride;
        double term = x[cur] * y[nxt] - x[nxt] * y[cur];

        if (term > clip) {
            acc += term - clip;
        } else if (term < -clip) {
            acc += term + clip;
        } else {
            acc += term * 0.25;
        }
    }

    if (acc < 0.0) {
        acc = -acc;
    }
    return acc;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double reduce_strided_cross_penalty(const double *x, const double *y, int count, int stride, double clip)
{
    if (count <= 1 || stride <= 0) {
        return 0.0;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(double);
    const double neg_clip = -clip;

    const size_t vlmax = __riscv_vsetvl_e64m1((size_t)(count - 1));
    vfloat64m1_t vacc = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
    int i = 0;

    while (i < count - 1) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(count - 1 - i));

        const double *x_cur_ptr = x + (ptrdiff_t)i * stride;
        const double *y_cur_ptr = y + (ptrdiff_t)i * stride;
        const double *x_nxt_ptr = x + (ptrdiff_t)(i + 1) * stride;
        const double *y_nxt_ptr = y + (ptrdiff_t)(i + 1) * stride;

        vfloat64m1_t vx_cur = __riscv_vlse64_v_f64m1(x_cur_ptr, byte_stride, vl);
        vfloat64m1_t vy_cur = __riscv_vlse64_v_f64m1(y_cur_ptr, byte_stride, vl);
        vfloat64m1_t vx_nxt = __riscv_vlse64_v_f64m1(x_nxt_ptr, byte_stride, vl);
        vfloat64m1_t vy_nxt = __riscv_vlse64_v_f64m1(y_nxt_ptr, byte_stride, vl);

        vfloat64m1_t vxy1 = __riscv_vfmul_vv_f64m1(vx_cur, vy_nxt, vl);
        vfloat64m1_t vxy2 = __riscv_vfmul_vv_f64m1(vx_nxt, vy_cur, vl);
        vfloat64m1_t vterm = __riscv_vfsub_vv_f64m1(vxy1, vxy2, vl);

        vfloat64m1_t v_mid = __riscv_vfmul_vf_f64m1(vterm, 0.25, vl);
        vbool64_t m_gt = __riscv_vmfgt_vf_f64m1_b64(vterm, clip, vl);
        vfloat64m1_t v_gt = __riscv_vfsub_vf_f64m1(vterm, clip, vl);
        vfloat64m1_t contrib = __riscv_vmerge_vvm_f64m1(v_mid, v_gt, m_gt, vl);

        vbool64_t m_lt = __riscv_vmflt_vf_f64m1_b64(vterm, neg_clip, vl);
        vfloat64m1_t v_lt = __riscv_vfadd_vf_f64m1(vterm, clip, vl);
        contrib = __riscv_vmerge_vvm_f64m1(contrib, v_lt, m_lt, vl);

        vacc = __riscv_vfadd_vv_f64m1(vacc, contrib, vl);

        i += (int)vl;
    }

    vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
    vfloat64m1_t vsum = __riscv_vfredosum_vs_f64m1_f64m1(vacc, vzero, vlmax);
    double acc = __riscv_vfmv_f_s_f64m1_f64(vsum);

    {
        int cur = (count - 1) * stride;
        int nxt = 0;
        double term = x[cur] * y[nxt] - x[nxt] * y[cur];
        if (term > clip) {
            acc += term - clip;
        } else if (term < neg_clip) {
            acc += term + clip;
        } else {
            acc += term * 0.25;
        }
    }

    if (acc < 0.0) {
        acc = -acc;
    }
    return acc;
}
