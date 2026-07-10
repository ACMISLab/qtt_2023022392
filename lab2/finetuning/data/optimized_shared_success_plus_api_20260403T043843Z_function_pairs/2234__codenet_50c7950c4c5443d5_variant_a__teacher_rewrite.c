/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2234
 * Dataset record id: teacher::codenet_50c7950c4c5443d5_variant_a::grounded_direct_v1
 * sample_id: codenet_50c7950c4c5443d5_variant_a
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
int build_strided_reduction(const int *src, int n, int stride,
                            int *log_tbl, int *peak_idx, int *block_score) {
    if (!src || !log_tbl || !peak_idx || !block_score || n <= 0 || stride <= 0) {
        return 0;
    }

    log_tbl[0] = -1;
    for (int i = 0; i < n; ++i) {
        int v = log_tbl[i];
        int t = i + 1;
        if ((t & (t - 1)) == 0) {
            v += 1;
        }
        log_tbl[i + 1] = v;
    }

    int blocks = 0;
    for (int base = 0; base < n; base += stride) {
        int end = base + stride;
        if (end > n) {
            end = n;
        }

        const int *p = src + base;
        int width = end - base;
        int best_val = p[0];
        int best_pos = base;
        int score = 0;

        for (int k = 0; k < width; ++k) {
            int cur = p[k];
            score += cur;

            if (cur > best_val) {
                best_val = cur;
                best_pos = base + k;
            } else if (cur == best_val && (k & 1)) {
                best_pos = base + k;
            }

            if (k >= 2 && p[k - 1] < p[k - 2] && cur > p[k - 1]) {
                score += cur - p[k - 1];
            }
        }

        peak_idx[blocks] = best_pos;
        block_score[blocks] = score;
        ++blocks;
    }

    return blocks;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_strided_reduction(const int *src, int n, int stride, int *log_tbl, int *peak_idx, int *block_score)
{
    if (!src || !log_tbl || !peak_idx || !block_score || n <= 0 || stride <= 0) {
        return 0;
    }

    log_tbl[0] = -1;
    for (int i = 0; i < n; ++i) {
        int v = log_tbl[i];
        int t = i + 1;
        if ((t & (t - 1)) == 0) {
            v += 1;
        }
        log_tbl[i + 1] = v;
    }

    int blocks = 0;
    for (int base = 0; base < n; base += stride) {
        int end = base + stride;
        if (end > n) {
            end = n;
        }

        const int *p = src + base;
        int width = end - base;
        int best_val = p[0];
        int best_pos = base;
        int score = 0;

        for (int k = 0; k < width; ++k) {
            int cur = p[k];
            if (cur > best_val) {
                best_val = cur;
                best_pos = base + k;
            } else if (cur == best_val && (k & 1)) {
                best_pos = base + k;
            }
        }

        if (width >= 1) {
            score += p[0];
        }
        if (width >= 2) {
            score += p[1];
        }

        if (width > 2) {
            int rem = width - 2;
            size_t vlmax = __riscv_vsetvl_e32m1((size_t)rem);
            int chunk = (int)vlmax;
            vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
            vint32m1_t vsum = vzero;

            for (int k = 2; k < width; k += chunk) {
                int remaining = width - k;
                size_t len = (size_t)((remaining < chunk) ? remaining : chunk);
                vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vid, (unsigned int)len, vlmax);

                vint32m1_t vcur =
                    __riscv_vle32_v_i32m1_m(m, (const int32_t *)(p + k), vlmax);
                vint32m1_t vprev1 =
                    __riscv_vle32_v_i32m1_m(m, (const int32_t *)(p + k - 1), vlmax);
                vint32m1_t vprev2 =
                    __riscv_vle32_v_i32m1_m(m, (const int32_t *)(p + k - 2), vlmax);

                vcur = __riscv_vmerge_vvm_i32m1(vzero, vcur, m, vlmax);
                vprev1 = __riscv_vmerge_vvm_i32m1(vzero, vprev1, m, vlmax);
                vprev2 = __riscv_vmerge_vvm_i32m1(vzero, vprev2, m, vlmax);

                vbool32_t m1 = __riscv_vmslt_vv_i32m1_b32(vprev1, vprev2, vlmax);
                vbool32_t m2 = __riscv_vmsgt_vv_i32m1_b32(vcur, vprev1, vlmax);
                vbool32_t mextra = __riscv_vmand_mm_b32(m1, m2, vlmax);
                mextra = __riscv_vmand_mm_b32(mextra, m, vlmax);

                vint32m1_t vextra = __riscv_vsub_vv_i32m1(vcur, vprev1, vlmax);
                vextra = __riscv_vmerge_vvm_i32m1(vzero, vextra, mextra, vlmax);

                vint32m1_t vterm = __riscv_vadd_vv_i32m1(vcur, vextra, vlmax);
                vsum = __riscv_vadd_vv_i32m1(vsum, vterm, vlmax);
            }

            vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vlmax);
            score += __riscv_vmv_x_s_i32m1_i32(vred);
        }

        peak_idx[blocks] = best_pos;
        block_score[blocks] = score;
        ++blocks;
    }

    return blocks;
}
