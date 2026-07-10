/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6871
 * Dataset record id: teacher::codenet_6e247e833e65ef2d_variant_a::grounded_direct_v1
 * sample_id: codenet_6e247e833e65ef2d_variant_a
 * split: val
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
int reduce_strided_disagreement(const int *a, const int *b, int length, int stride) {
    if (a == 0 || b == 0 || length <= 0 || stride <= 0) {
        return -1;
    }

    int score = 0;
    for (int start = 0; start < stride; ++start) {
        for (int idx = start; idx < length; idx += stride) {
            int diff = a[idx] - b[idx];
            if (diff == 0) {
                score += 2;
            } else {
                if (diff < 0) {
                    diff = -diff;
                }
                if (diff > 7) {
                    score -= 7;
                } else {
                    score -= diff;
                }
            }
        }
    }

    return score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reduce_strided_disagreement(const int *a, const int *b, int length, int stride)
{
    if (a == 0 || b == 0 || length <= 0 || stride <= 0) {
        return -1;
    }

    (void)stride;

    int i = 0;
    int score_tail = 0;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)length);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vtwo = __riscv_vmv_v_x_i32m1(2, vlmax);

    for (; i + (int)vlmax <= length; i += (int)vlmax) {
        size_t vl = vlmax;
        vint32m1_t va = __riscv_vle32_v_i32m1(a + i, vl);
        vint32m1_t vb = __riscv_vle32_v_i32m1(b + i, vl);
        vint32m1_t vdiff = __riscv_vsub_vv_i32m1(va, vb, vl);

        vbool32_t meq0 = __riscv_vmseq_vx_i32m1_b32(vdiff, 0, vl);
        vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vdiff, 0, vl);

        vint32m1_t vneg = __riscv_vneg_v_i32m1(vdiff, vl);
        vint32m1_t vabs = __riscv_vmerge_vvm_i32m1(vdiff, vneg, mneg, vl);

        vint32m1_t vclamp = __riscv_vmin_vx_i32m1(vabs, 7, vl);
        vint32m1_t vcontrib = __riscv_vneg_v_i32m1(vclamp, vl);
        vcontrib = __riscv_vmerge_vvm_i32m1(vcontrib, vtwo, meq0, vl);

        vacc = __riscv_vadd_vv_i32m1(vacc, vcontrib, vl);
    }

    for (; i < length; ++i) {
        int diff = a[i] - b[i];
        if (diff == 0) {
            score_tail += 2;
        } else {
            if (diff < 0) {
                diff = -diff;
            }
            if (diff > 7) {
                score_tail -= 7;
            } else {
                score_tail -= diff;
            }
        }
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    int score = __riscv_vmv_x_s_i32m1_i32(vsum);

    return score + score_tail;
}
