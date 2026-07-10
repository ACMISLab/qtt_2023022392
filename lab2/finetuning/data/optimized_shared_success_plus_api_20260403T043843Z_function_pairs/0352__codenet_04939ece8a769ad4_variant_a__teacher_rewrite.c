/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0352
 * Dataset record id: teacher::codenet_04939ece8a769ad4_variant_a::grounded_direct_v1
 * sample_id: codenet_04939ece8a769ad4_variant_a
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
int reduce_custom_order_penalty(const char *letters, int length, const char *order, int order_len, int stride, int *violation_marks) {
    int rank[26];
    int i;
    int monotonic_gain = 0;
    int disorder_penalty = 0;

    if (letters == 0 || order == 0 || length <= 1 || order_len <= 0) {
        return 0;
    }
    if (stride < 1) {
        stride = 1;
    }

    for (i = 0; i < 26; ++i) {
        rank[i] = -1;
    }

    for (i = 0; i < order_len; ++i) {
        char c = order[i];
        if (c >= 'a' && c <= 'z' && rank[c - 'a'] == -1) {
            rank[c - 'a'] = i;
        }
    }

    if (violation_marks != 0) {
        for (i = 0; i < length; ++i) {
            violation_marks[i] = 0;
        }
    }

    for (i = 0; i + stride < length; ++i) {
        const char *p = letters + i;
        char left = p[0];
        char right = p[stride];
        int lrank, rrank;

        if (left < 'a' || left > 'z' || right < 'a' || right > 'z') {
            continue;
        }

        lrank = rank[left - 'a'];
        rrank = rank[right - 'a'];
        if (lrank < 0 || rrank < 0) {
            continue;
        }

        if (lrank <= rrank) {
            monotonic_gain += (rrank - lrank);
        } else {
            int d = lrank - rrank;
            disorder_penalty += d;
            if (violation_marks != 0) {
                violation_marks[i] = d;
            }
        }
    }

    return monotonic_gain - disorder_penalty * 2;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reduce_custom_order_penalty(const char *letters, int length, const char *order, int order_len, int stride, int *violation_marks)
{
    int monotonic_gain = 0;
    int disorder_penalty = 0;

    if (letters == 0 || order == 0 || length <= 1 || order_len <= 0) {
        return 0;
    }
    if (stride < 1) {
        stride = 1;
    }

    int rank256[256];
    for (int i = 0; i < 256; ++i) {
        rank256[i] = -1;
    }

    for (int i = 0; i < order_len; ++i) {
        unsigned char c = (unsigned char)order[i];
        if (c >= (unsigned char)'a' && c <= (unsigned char)'z' && rank256[c] == -1) {
            rank256[c] = i;
        }
    }

    if (violation_marks != 0) {
        int j = 0;
        while (j < length) {
            size_t vl = __riscv_vsetvl_e32m4((size_t)(length - j));
            vint32m4_t vzero = __riscv_vmv_v_x_i32m4(0, vl);
            __riscv_vse32_v_i32m4((int32_t *)(violation_marks + j), vzero, vl);
            j += (int)vl;
        }
    }

    int limit = length - stride;
    if (limit <= 0) {
        return 0;
    }

    int i = 0;
    while (i < limit) {
        size_t vl = __riscv_vsetvl_e32m4((size_t)(limit - i));

        vuint8m1_t vleft = __riscv_vle8_v_u8m1((const uint8_t *)(letters + i), vl);
        vuint8m1_t vright = __riscv_vle8_v_u8m1((const uint8_t *)(letters + i + stride), vl);

        vuint32m4_t idxL = __riscv_vzext_vf4_u32m4(vleft, vl);
        vuint32m4_t idxR = __riscv_vzext_vf4_u32m4(vright, vl);
        idxL = __riscv_vsll_vx_u32m4(idxL, 2, vl);
        idxR = __riscv_vsll_vx_u32m4(idxR, 2, vl);

        vint32m4_t lrank = __riscv_vluxei32_v_i32m4((const int32_t *)rank256, idxL, vl);
        vint32m4_t rrank = __riscv_vluxei32_v_i32m4((const int32_t *)rank256, idxR, vl);

        vbool8_t lneg = __riscv_vmslt_vx_i32m4_b8(lrank, 0, vl);
        vbool8_t rneg = __riscv_vmslt_vx_i32m4_b8(rrank, 0, vl);
        vbool8_t lvalid = __riscv_vmnot_m_b8(lneg, vl);
        vbool8_t rvalid = __riscv_vmnot_m_b8(rneg, vl);
        vbool8_t valid = __riscv_vmand_mm_b8(lvalid, rvalid, vl);

        vint32m4_t diff_lr = __riscv_vsub_vv_i32m4(lrank, rrank, vl);
        vbool8_t ordered = __riscv_vmslt_vx_i32m4_b8(diff_lr, 1, vl);
        vbool8_t gain_mask = __riscv_vmand_mm_b8(valid, ordered, vl);
        vbool8_t disorder_mask = __riscv_vmand_mm_b8(valid, __riscv_vmnot_m_b8(ordered, vl), vl);

        vint32m4_t gain_raw = __riscv_vsub_vv_i32m4(rrank, lrank, vl);
        vint32m4_t vgain = __riscv_vmerge_vxm_i32m4(gain_raw, 0, gain_mask, vl);
        vint32m4_t vpen = __riscv_vmerge_vxm_i32m4(diff_lr, 0, disorder_mask, vl);

        if (violation_marks != 0) {
            __riscv_vse32_v_i32m4((int32_t *)(violation_marks + i), vpen, vl);
        }

        vint32m1_t vzero1 = __riscv_vmv_v_x_i32m1(0, 1);
        monotonic_gain += __riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m4_i32m1(vgain, vzero1, vl));
        disorder_penalty += __riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m4_i32m1(vpen, vzero1, vl));

        i += (int)vl;
    }

    return monotonic_gain - disorder_penalty * 2;
}
