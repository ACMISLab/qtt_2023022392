/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6306
 * Dataset record id: teacher::codenet_2ab80d2bfa9d53a1_variant_a::skeleton_first_v1
 * sample_id: codenet_2ab80d2bfa9d53a1_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
 * profile_bucket: vec1d_int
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
int strided_clipped_prefix_score(const int *src, int n, int stride, int clip, int *prefix)
{
    if (src == 0 || prefix == 0 || n <= 0 || stride <= 0 || clip < 0) {
        return 0;
    }

    int running = 0;
    for (int i = 0; i < n; ++i) {
        int idx = i * stride;
        int v = src[idx];

        if (i > 0) {
            int prev = src[(i - 1) * stride];
            int diff = v - prev;
            if (diff > clip) {
                v = prev + clip;
            } else if (diff < -clip) {
                v = prev - clip;
            }
        }

        if (v >= 0) {
            running += v;
        } else {
            running += v / 2;
        }

        prefix[i] = running;
    }

    int score = 0;
    for (int i = 0; i < n; ++i) {
        if (prefix[i] > 0) {
            score += prefix[i];
        }
    }

    return score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int strided_clipped_prefix_score(const int *src, int n, int stride, int clip, int *prefix)
{
    if (src == 0 || prefix == 0 || n <= 0 || stride <= 0 || clip < 0) {
        return 0;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    int running = 0;
    int prev_raw = 0;
    size_t vl_init = __riscv_vsetvl_e32m1((size_t)n);
    vint32m1_t score_acc = __riscv_vmv_v_x_i32m1(0, vl_init);

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vint32m1_t vraw = __riscv_vlse32_v_i32m1(src + (ptrdiff_t)i * (ptrdiff_t)stride, byte_stride, vl);

        int prev_scalar = (i == 0) ? src[0] : prev_raw;
        vint32m1_t vprev = __riscv_vslide1up_vx_i32m1(vraw, prev_scalar, vl);

        vint32m1_t diff = __riscv_vsub_vv_i32m1(vraw, vprev, vl);
        vbool32_t m_hi = __riscv_vmsgt_vx_i32m1_b32(diff, clip, vl);
        vbool32_t m_lo = __riscv_vmslt_vx_i32m1_b32(diff, -clip, vl);

        vint32m1_t v_hi = __riscv_vadd_vx_i32m1(vprev, clip, vl);
        vint32m1_t v_lo = __riscv_vsub_vx_i32m1(vprev, clip, vl);

        vint32m1_t v = __riscv_vmerge_vvm_i32m1(vraw, v_hi, m_hi, vl);
        v = __riscv_vmerge_vvm_i32m1(v, v_lo, m_lo, vl);

        vbool32_t m_neg = __riscv_vmslt_vx_i32m1_b32(v, 0, vl);
        vint32m1_t half = __riscv_vsra_vx_i32m1(v, 1, vl);
        vint32m1_t corr = __riscv_vand_vx_i32m1(v, 1, vl);
        corr = __riscv_vmerge_vvm_i32m1(__riscv_vmv_v_x_i32m1(0, vl), corr, m_neg, vl);
        half = __riscv_vadd_vv_i32m1(half, corr, vl);
        vint32m1_t t = __riscv_vmerge_vvm_i32m1(v, half, m_neg, vl);

        vint32m1_t pref = __riscv_vadd_vx_i32m1(t, running, vl);
        for (size_t iter = 1; iter < vl; ++iter) {
            vint32m1_t prevp = __riscv_vslide1up_vx_i32m1(pref, running, vl);
            pref = __riscv_vadd_vv_i32m1(t, prevp, vl);
        }

        __riscv_vse32_v_i32m1(prefix + i, pref, vl);
        running = prefix[i + (int)vl - 1];
        prev_raw = src[(ptrdiff_t)(i + (int)vl - 1) * (ptrdiff_t)stride];

        vbool32_t m_pos = __riscv_vmsgt_vx_i32m1_b32(pref, 0, vl);
        vint32m1_t addv = __riscv_vmerge_vvm_i32m1(__riscv_vmv_v_x_i32m1(0, vl), pref, m_pos, vl);
        score_acc = __riscv_vadd_vv_i32m1(score_acc, addv, vl);

        i += (int)vl;
    }

    int tmp[vl_init];
    __riscv_vse32_v_i32m1(tmp, score_acc, vl_init);
    int score = 0;
    for (size_t k = 0; k < vl_init; ++k) {
        score += tmp[k];
    }

    return score;
}
