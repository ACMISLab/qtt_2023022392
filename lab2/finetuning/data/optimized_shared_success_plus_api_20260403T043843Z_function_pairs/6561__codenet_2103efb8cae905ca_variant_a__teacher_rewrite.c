/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6561
 * Dataset record id: teacher::codenet_2103efb8cae905ca_variant_a::invalid_symbol_blacklist_retry_v1
 * sample_id: codenet_2103efb8cae905ca_variant_a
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
int stride_match_reduce(const unsigned char *text, int n, const unsigned char *pattern, int m,
                        int stride, int max_mismatch, int *best_shift, int *score_sum)
{
    if (best_shift) *best_shift = -1;
    if (score_sum) *score_sum = 0;

    if (!text || !pattern || n <= 0 || m <= 0 || m > n) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }
    if (max_mismatch < 0) {
        max_mismatch = 0;
    }

    int shift = 0;
    int accepted = 0;
    int best_score = 2147483647;
    int total_score = 0;

    while (shift <= n - m) {
        int j = m - 1;
        int mismatch = 0;
        int local_score = 0;

        while (j >= 0) {
            unsigned char tv = text[shift + j];
            unsigned char pv = pattern[j];

            if (tv != pv) {
                int d = (int)tv - (int)pv;
                if (d < 0) d = -d;
                local_score += d;
                mismatch++;
                if (mismatch > max_mismatch) {
                    break;
                }
            } else {
                local_score += (int)tv;
            }
            j--;
        }

        if (j < 0) {
            accepted++;
            total_score += local_score;
            if (local_score < best_score) {
                best_score = local_score;
                if (best_shift) *best_shift = shift;
            }
            shift += stride;
        } else {
            int back = j - 1;
            while (back >= 0 && pattern[back] != text[shift + j]) {
                back--;
            }
            if (back < 0) {
                shift += j + 1;
            } else {
                shift += j - back;
            }
        }
    }

    if (score_sum) *score_sum = total_score;
    return accepted;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
#include <riscv_vector.h>
#include <stddef.h>
#include <stdint.h>

int stride_match_reduce(const unsigned char *text, int n, const unsigned char *pattern, int m,
                        int stride, int max_mismatch, int *best_shift, int *score_sum)
{
    if (best_shift) *best_shift = -1;
    if (score_sum) *score_sum = 0;

    if (!text || !pattern || n <= 0 || m <= 0 || m > n) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }
    if (max_mismatch < 0) {
        max_mismatch = 0;
    }

    const uint8_t *t8 = (const uint8_t *)text;
    const uint8_t *p8 = (const uint8_t *)pattern;

    int shift = 0;
    int accepted = 0;
    int best_score = 2147483647;
    int total_score = 0;

    const size_t vl32max = __riscv_vsetvl_e32m1((size_t)-1);

    while (shift <= n - m) {
        int j = m - 1;
        int mismatch = 0;
        int broke = 0;

        vuint32m1_t score_acc = __riscv_vmv_v_x_u32m1(0, vl32max);

        while (j >= 0) {
            size_t vl = __riscv_vsetvl_e8mf4((size_t)(j + 1));
            int start = j + 1 - (int)vl;

            vuint8mf4_t vt = __riscv_vle8_v_u8mf4(t8 + (size_t)shift + (size_t)start, vl);
            vuint8mf4_t vp = __riscv_vle8_v_u8mf4(p8 + (size_t)start, vl);

            vbool32_t meq = __riscv_vmseq_vv_u8mf4_b32(vt, vp, vl);
            vbool32_t mne = __riscv_vmnot_m_b32(meq, vl);
            size_t mis = __riscv_vcpop_m_b32(mne, vl);

            if (mismatch + (int)mis <= max_mismatch) {
                mismatch += (int)mis;

                vuint8mf4_t vmax = __riscv_vmaxu_vv_u8mf4(vt, vp, vl);
                vuint8mf4_t vmin = __riscv_vminu_vv_u8mf4(vt, vp, vl);
                vuint8mf4_t vabs = __riscv_vsub_vv_u8mf4(vmax, vmin, vl);
                vuint8mf4_t vcontrib8 = __riscv_vmerge_vvm_u8mf4(vabs, vt, meq, vl);

                vuint32m1_t vcontrib32 = __riscv_vzext_vf4_u32m1(vcontrib8, vl);
                score_acc = __riscv_vadd_vv_u32m1(score_acc, vcontrib32, vl);

                j = start - 1;
                continue;
            }

            // Exceeded within this block: reproduce scalar early-exit to find
            // the exact break position `j` (score for rejected shifts is unused).
            for (int idx = j; idx >= start; --idx) {
                unsigned char tv = text[shift + idx];
                unsigned char pv = pattern[idx];
                if (tv != pv) {
                    mismatch++;
                    if (mismatch > max_mismatch) {
                        j = idx;
                        broke = 1;
                        break;
                    }
                }
            }
            break;
        }

        if (!broke && j < 0) {
            vuint32m1_t vzero = __riscv_vmv_v_x_u32m1(0, vl32max);
            vuint32m1_t vrs = __riscv_vredsum_vs_u32m1_u32m1(score_acc, vzero, vl32max);
            uint32_t local_score_u = __riscv_vmv_x_s_u32m1_u32(vrs);
            int local_score = (int)local_score_u;

            accepted++;
            total_score += local_score;
            if (local_score < best_score) {
                best_score = local_score;
                if (best_shift) *best_shift = shift;
            }
            shift += stride;
        } else {
            int back = j - 1;
            while (back >= 0 && pattern[back] != text[shift + j]) {
                back--;
            }
            if (back < 0) {
                shift += j + 1;
            } else {
                shift += j - back;
            }
        }
    }

    if (score_sum) *score_sum = total_score;
    return accepted;
}
