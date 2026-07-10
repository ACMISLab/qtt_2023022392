/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0376
 * Dataset record id: teacher::codenet_06495c9cdc71e395_variant_a::grounded_direct_v1
 * sample_id: codenet_06495c9cdc71e395_variant_a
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
int ranked_stride_difference_score(const int *a, const int *b, const int *rank, int rank_size, int length, int stride, int stop_penalty) {
    int vote = 0;
    int penalty = 0;

    for (int i = 0; i < length; ++i) {
        int offset = i * stride;
        int va = *(a + offset);
        int vb = *(b + offset);
        int diff;

        if ((unsigned)va < (unsigned)rank_size && (unsigned)vb < (unsigned)rank_size) {
            diff = rank[va] - rank[vb];
        } else {
            diff = va - vb;
        }

        if (diff < 0) {
            vote -= 1;
            penalty += -diff;
        } else if (diff > 0) {
            vote += 1;
            penalty += diff;
        }

        if (penalty >= stop_penalty) {
            break;
        }
    }

    if (vote < 0) {
        return -penalty;
    }
    if (vote > 0) {
        return penalty;
    }
    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int ranked_stride_difference_score(const int *a, const int *b, const int *rank, int rank_size, int length, int stride, int stop_penalty)
{
    int vote = 0;
    int penalty = 0;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    int i = 0;
    while (i < length) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(length - i));

        const int *ap = a + (ptrdiff_t)i * (ptrdiff_t)stride;
        const int *bp = b + (ptrdiff_t)i * (ptrdiff_t)stride;
        vint32m1_t va = __riscv_vlse32_v_i32m1(ap, byte_stride, vl);
        vint32m1_t vb = __riscv_vlse32_v_i32m1(bp, byte_stride, vl);

        vbool32_t va_ge0 = __riscv_vmsge_vx_i32m1_b32(va, 0, vl);
        vbool32_t vb_ge0 = __riscv_vmsge_vx_i32m1_b32(vb, 0, vl);
        vbool32_t va_lt = __riscv_vmslt_vx_i32m1_b32(va, rank_size, vl);
        vbool32_t vb_lt = __riscv_vmslt_vx_i32m1_b32(vb, rank_size, vl);

        vbool32_t inrange = __riscv_vmand_mm_b32(va_ge0, vb_ge0, vl);
        inrange = __riscv_vmand_mm_b32(inrange, va_lt, vl);
        inrange = __riscv_vmand_mm_b32(inrange, vb_lt, vl);

        vuint32m1_t idxa = __riscv_vreinterpret_v_i32m1_u32m1(va);
        vuint32m1_t idxb = __riscv_vreinterpret_v_i32m1_u32m1(vb);
        idxa = __riscv_vsll_vx_u32m1(idxa, 2, vl);
        idxb = __riscv_vsll_vx_u32m1(idxb, 2, vl);

        vint32m1_t ra = __riscv_vluxei32_v_i32m1_m(inrange, rank, idxa, vl);
        vint32m1_t rb = __riscv_vluxei32_v_i32m1_m(inrange, rank, idxb, vl);
        vint32m1_t diff_rank = __riscv_vsub_vv_i32m1(ra, rb, vl);
        vint32m1_t diff_else = __riscv_vsub_vv_i32m1(va, vb, vl);
        vint32m1_t diff = __riscv_vmerge_vvm_i32m1(diff_else, diff_rank, inrange, vl);

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(diff, 0, vl);
        vbool32_t mpos = __riscv_vmsgt_vx_i32m1_b32(diff, 0, vl);

        vint32m1_t negdiff = __riscv_vsub_vv_i32m1(vzero, diff, vl);
        vint32m1_t absdiff = __riscv_vmerge_vvm_i32m1(diff, negdiff, mneg, vl);

        vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
        vint32m1_t vminusone = __riscv_vmv_v_x_i32m1(-1, vl);
        vint32m1_t vpos = __riscv_vmerge_vxm_i32m1(vone, 0, mpos, vl);
        vint32m1_t vneg = __riscv_vmerge_vxm_i32m1(vminusone, 0, mneg, vl);
        vint32m1_t vvote = __riscv_vadd_vv_i32m1(vpos, vneg, vl);

        vint32m1_t z1 = __riscv_vmv_v_x_i32m1(0, 1);
        vint32m1_t sum_abs_vec = __riscv_vredsum_vs_i32m1_i32m1(absdiff, z1, vl);
        vint32m1_t sum_vote_vec = __riscv_vredsum_vs_i32m1_i32m1(vvote, z1, vl);
        int sum_abs = 0;
        int sum_vote = 0;
        __riscv_vse32_v_i32m1(&sum_abs, sum_abs_vec, 1);
        __riscv_vse32_v_i32m1(&sum_vote, sum_vote_vec, 1);

        if (penalty + sum_abs < stop_penalty) {
            penalty += sum_abs;
            vote += sum_vote;
            i += (int)vl;
            continue;
        }

        for (; i < length; ++i) {
            int offset = i * stride;
            int va_s = *(a + offset);
            int vb_s = *(b + offset);
            int diff_s;

            if ((unsigned)va_s < (unsigned)rank_size && (unsigned)vb_s < (unsigned)rank_size) {
                diff_s = rank[va_s] - rank[vb_s];
            } else {
                diff_s = va_s - vb_s;
            }

            if (diff_s < 0) {
                vote -= 1;
                penalty += -diff_s;
            } else if (diff_s > 0) {
                vote += 1;
                penalty += diff_s;
            }

            if (penalty >= stop_penalty) {
                break;
            }
        }
        break;
    }

    if (vote < 0) {
        return -penalty;
    }
    if (vote > 0) {
        return penalty;
    }
    return 0;
}
