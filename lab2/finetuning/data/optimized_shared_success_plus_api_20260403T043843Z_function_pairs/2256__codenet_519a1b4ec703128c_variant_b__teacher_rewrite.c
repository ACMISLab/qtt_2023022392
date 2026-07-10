/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2256
 * Dataset record id: teacher::codenet_519a1b4ec703128c_variant_b::grounded_direct_v1
 * sample_id: codenet_519a1b4ec703128c_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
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
int longest_common_substring_length_grid(const char *a, int len_a,
                                         const char *b, int len_b,
                                         int *dp, int stride) {
    int i, j;
    int best = 0;

    if (!a || !b || !dp || len_a < 0 || len_b < 0 || stride < (len_b + 1)) {
        return -1;
    }

    for (j = 0; j <= len_b; ++j) {
        dp[j] = 0;
    }
    for (i = 1; i <= len_a; ++i) {
        dp[i * stride] = 0;
    }

    for (i = 1; i <= len_a; ++i) {
        for (j = 1; j <= len_b; ++j) {
            int idx = i * stride + j;
            if (a[i - 1] == b[j - 1]) {
                dp[idx] = dp[(i - 1) * stride + (j - 1)] + 1;
                if (dp[idx] > best) {
                    best = dp[idx];
                }
            } else {
                dp[idx] = 0;
            }
        }
    }

    return best;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int longest_common_substring_length_grid(const char *a, int len_a, const char *b, int len_b, int *dp, int stride)
{
    int best = 0;

    if (!a || !b || !dp || len_a < 0 || len_b < 0 || stride < (len_b + 1)) {
        return -1;
    }

    const size_t vlmax = __riscv_vsetvlmax_e32m4();
    const vuint32m4_t vid = __riscv_vid_v_u32m4(vlmax);
    const vint32m4_t vzero32 = __riscv_vmv_v_x_i32m4(0, vlmax);

    const int row0_len = len_b + 1;
    for (int j = 0; j < row0_len; j += (int)vlmax) {
        const int remaining = row0_len - j;
        const vbool8_t m_act = __riscv_vmsltu_vx_u32m4_b8(vid, (uint32_t)remaining, vlmax);
        __riscv_vse32_v_i32m4_m(m_act, (int32_t *)(dp + j), vzero32, vlmax);
    }

    for (int i = 1; i <= len_a; ++i) {
        dp[i * stride] = 0;
    }

    for (int i = 1; i <= len_a; ++i) {
        const uint8_t ai = (uint8_t)a[i - 1];
        int *cur_row = dp + i * stride;
        const int *prev_row = dp + (i - 1) * stride;

        vint32m4_t vmaxv = vzero32;

        for (int j = 1; j <= len_b; j += (int)vlmax) {
            const int remaining = len_b - j + 1;
            const vbool8_t m_act = __riscv_vmsltu_vx_u32m4_b8(vid, (uint32_t)remaining, vlmax);

            const vint32m4_t vprev_diag =
                __riscv_vle32_v_i32m4_m(m_act, (const int32_t *)(prev_row + (j - 1)), vlmax);
            const vuint8m1_t vb = __riscv_vle8_v_u8m1_m(m_act, (const uint8_t *)(b + (j - 1)), vlmax);

            vbool8_t m_match = __riscv_vmseq_vx_u8m1_b8(vb, ai, vlmax);
            m_match = __riscv_vmand_mm_b8(m_match, m_act, vlmax);

            const vint32m4_t vplus1 = __riscv_vadd_vx_i32m4(vprev_diag, 1, vlmax);
            const vint32m4_t vout = __riscv_vmerge_vvm_i32m4(vzero32, vplus1, m_match, vlmax);

            __riscv_vse32_v_i32m4_m(m_act, (int32_t *)(cur_row + j), vout, vlmax);
            vmaxv = __riscv_vmax_vv_i32m4(vmaxv, vout, vlmax);
        }

        const vint32m1_t vinit0 = __riscv_vmv_v_x_i32m1(0, 1);
        const vint32m1_t vred = __riscv_vredmax_vs_i32m4_i32m1(vmaxv, vinit0, vlmax);
        const int row_best = __riscv_vmv_x_s_i32m1_i32(vred);
        if (row_best > best) {
            best = row_best;
        }
    }

    return best;
}
