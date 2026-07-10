/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4493
 * Dataset record id: teacher::codenet_ad2cf66c3dc7f3e8_variant_a::grounded_direct_v1
 * sample_id: codenet_ad2cf66c3dc7f3e8_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
int stride_alignment_penalty(const int *a, const int *b, int n, int stride) {
    int i, j;
    int score = 0;

    if (n <= 0) return 0;
    if (stride <= 0) stride = 1;

    for (i = 0; i < n; i += stride) {
        int value = *(a + i);
        int best_dist = n + 1;
        int found = 0;

        for (j = i % stride; j < n; j += stride) {
            if (value == *(b + j)) {
                int dist = i - j;
                if (dist < 0) dist = -dist;
                if (dist < best_dist) best_dist = dist;
                found = 1;
                if (dist == 0) break;
            }
        }

        if (found) {
            if (best_dist == 0) {
                score += 2;
            } else {
                score -= best_dist;
            }
        } else {
            score -= 3;
        }
    }

    return score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stride_alignment_penalty(const int *a, const int *b, int n, int stride)
{
    int i, score = 0;

    if (n <= 0) return 0;
    if (stride <= 0) stride = 1;

    int count = (n + stride - 1) / stride;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    for (i = 0; i < n; i += stride) {
        int value = *(a + i);
        int best_dist = n + 1;
        int i_idx = i / stride;

        for (int k = 0; k < count && best_dist != 0;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(count - k));

            vint32m1_t vb = __riscv_vlse32_v_i32m1(b + k * stride, byte_stride, vl);
            vbool32_t m_match = __riscv_vmseq_vx_i32m1_b32(vb, value, vl);

            vuint32m1_t vj_u =
                __riscv_vadd_vx_u32m1(__riscv_vid_v_u32m1(vl), (uint32_t)k, vl);
            vint32m1_t vj_idx = __riscv_vreinterpret_v_u32m1_i32m1(vj_u);
            vint32m1_t vdiff = __riscv_vsub_vx_i32m1(vj_idx, i_idx, vl);
            vint32m1_t vabs = __riscv_vmax_vv_i32m1(vdiff, __riscv_vneg_v_i32m1(vdiff, vl), vl);
            vint32m1_t vdist = __riscv_vmul_vx_i32m1(vabs, stride, vl);

            vint32m1_t vbig = __riscv_vmv_v_x_i32m1(n + 1, vl);
            vbool32_t m_nomatch = __riscv_vmnot_m_b32(m_match, vl);
            vdist = __riscv_vmax_vv_i32m1_m(m_nomatch, vdist, vbig, vl);

            vint32m1_t vred = __riscv_vredmin_vs_i32m1_i32m1(vdist, vbig, vl);
            int chunk_best = __riscv_vmv_x_s_i32m1_i32(vred);
            if (chunk_best < best_dist) {
                best_dist = chunk_best;
            }

            k += (int)vl;
        }

        if (best_dist != n + 1) {
            if (best_dist == 0) {
                score += 2;
            } else {
                score -= best_dist;
            }
        } else {
            score -= 3;
        }
    }

    return score;
}
