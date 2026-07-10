/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0486
 * Dataset record id: teacher::codenet_0df1f5b2dc06497c_variant_a::grounded_direct_v1
 * sample_id: codenet_0df1f5b2dc06497c_variant_a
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
int score_strided_cross_similarity(const int *a, const int *b, int n, int stride, int near_gap) {
    if (!a || !b || n <= 0 || stride <= 0) {
        return 0;
    }

    int score = 0;
    for (int i = 0; i < n; ++i) {
        int ai = *(a + i * stride);
        int matched = 0;
        int best_gap = near_gap + 1;

        for (int j = 0; j < n; ++j) {
            if (j == i) {
                continue;
            }

            int bj = *(b + j * stride);
            int diff = ai - bj;
            if (diff < 0) {
                diff = -diff;
            }

            if (diff == 0) {
                score += 3;
                matched = 1;
                break;
            }

            if (diff < best_gap) {
                best_gap = diff;
            }
        }

        if (!matched) {
            if (best_gap <= near_gap) {
                score += (near_gap - best_gap + 1);
            } else {
                score -= 1;
            }
        }
    }

    return score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int score_strided_cross_similarity(const int *a, const int *b, int n, int stride, int near_gap)
{
    if (!a || !b || n <= 0 || stride <= 0) {
        return 0;
    }

    int score = 0;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    for (int i = 0; i < n; ++i) {
        int ai = *(a + (ptrdiff_t)i * stride);
        int matched = 0;
        int best_gap = near_gap + 1;

        for (int j = 0; j < n;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - j));
            vint32m1_t vb = __riscv_vlse32_v_i32m1(b + (ptrdiff_t)j * stride, byte_stride, vl);

            vbool32_t m_eq = __riscv_vmseq_vx_i32m1_b32(vb, ai, vl);
            bool has_self = false;
            vbool32_t mself;
            if (i >= j && i < j + (int)vl) {
                has_self = true;
                vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
                mself = __riscv_vmseq_vx_u32m1_b32(vid, (uint32_t)(i - j), vl);
                m_eq = __riscv_vmandn_mm_b32(m_eq, mself, vl);
            }

            if (__riscv_vcpop_m_b32(m_eq, vl) != 0) {
                score += 3;
                matched = 1;
                break;
            }

            vint32m1_t vdiff = __riscv_vsub_vx_i32m1(vb, ai, vl);
            vbool32_t m_neg = __riscv_vmslt_vx_i32m1_b32(vdiff, 0, vl);
            vint32m1_t vneg = __riscv_vneg_v_i32m1(vdiff, vl);
            vint32m1_t vabs = __riscv_vmerge_vvm_i32m1(vdiff, vneg, m_neg, vl);
            if (has_self) {
                vint32m1_t vmax = __riscv_vmv_v_x_i32m1(2147483647, vl);
                vabs = __riscv_vmerge_vvm_i32m1(vabs, vmax, mself, vl);
            }

            vint32m1_t vinit = __riscv_vmv_v_x_i32m1(best_gap, vl);
            vint32m1_t vmin = __riscv_vredmin_vs_i32m1_i32m1(vabs, vinit, vl);
            best_gap = (int)__riscv_vmv_x_s_i32m1_i32(vmin);

            j += (int)vl;
        }

        if (!matched) {
            if (best_gap <= near_gap) {
                score += (near_gap - best_gap + 1);
            } else {
                score -= 1;
            }
        }
    }

    return score;
}
