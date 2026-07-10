/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4420
 * Dataset record id: teacher::codenet_ab32cdb465fa7b95_variant_b::grounded_direct_v1
 * sample_id: codenet_ab32cdb465fa7b95_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
 * profile_bucket: mat2d_int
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
int count_matching_letter_blocks(const unsigned char *grid, int rows, int cols, int grid_stride,
                                 const unsigned char *pattern, int p_rows, int p_cols, int pattern_stride) {
    if (!grid || !pattern || rows <= 0 || cols <= 0 || p_rows <= 0 || p_cols <= 0 ||
        p_rows > rows || p_cols > cols || grid_stride < cols || pattern_stride < p_cols) {
        return 0;
    }

    int target_cnt[26];
    for (int i = 0; i < 26; i++) {
        target_cnt[i] = 0;
    }

    for (int r = 0; r < p_rows; r++) {
        const unsigned char *prow = pattern + r * pattern_stride;
        for (int c = 0; c < p_cols; c++) {
            unsigned char ch = prow[c];
            if (ch >= 'a' && ch <= 'z') {
                target_cnt[ch - 'a']++;
            }
        }
    }

    int matches = 0;
    for (int top = 0; top <= rows - p_rows; top++) {
        for (int left = 0; left <= cols - p_cols; left++) {
            int block_cnt[26];
            for (int i = 0; i < 26; i++) {
                block_cnt[i] = 0;
            }

            for (int r = 0; r < p_rows; r++) {
                const unsigned char *grow = grid + (top + r) * grid_stride + left;
                for (int c = 0; c < p_cols; c++) {
                    unsigned char ch = grow[c];
                    if (ch >= 'a' && ch <= 'z') {
                        block_cnt[ch - 'a']++;
                    }
                }
            }

            int same = 1;
            for (int k = 0; k < 26; k++) {
                if (block_cnt[k] != target_cnt[k]) {
                    same = 0;
                    break;
                }
            }

            if (same) {
                matches++;
            }
        }
    }

    return matches;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_matching_letter_blocks(const unsigned char *grid, int rows, int cols, int grid_stride,
                                 const unsigned char *pattern, int p_rows, int p_cols, int pattern_stride) {
    if (!grid || !pattern || rows <= 0 || cols <= 0 || p_rows <= 0 || p_cols <= 0 ||
        p_rows > rows || p_cols > cols || grid_stride < cols || pattern_stride < p_cols) {
        return 0;
    }

    int target_cnt[26];
    for (int i = 0; i < 26; i++) {
        target_cnt[i] = 0;
    }

    for (int r = 0; r < p_rows; r++) {
        const unsigned char *prow = pattern + r * pattern_stride;
        for (int c = 0; c < p_cols; c++) {
            unsigned char ch = prow[c];
            if (ch >= 'a' && ch <= 'z') {
                target_cnt[ch - 'a']++;
            }
        }
    }

    int matches = 0;
    for (int top = 0; top <= rows - p_rows; top++) {
        for (int left = 0; left <= cols - p_cols; left++) {
            int block_cnt[26];
            for (int i = 0; i < 26; i++) {
                block_cnt[i] = 0;
            }

            for (int r = 0; r < p_rows; r++) {
                const unsigned char *grow = grid + (top + r) * grid_stride + left;
                for (int c = 0; c < p_cols; c++) {
                    unsigned char ch = grow[c];
                    if (ch >= 'a' && ch <= 'z') {
                        block_cnt[ch - 'a']++;
                    }
                }
            }

            int same = 1;
            int k = 0;
            while (k < 26) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(26 - k));
                vint32m1_t vb = __riscv_vle32_v_i32m1((const int32_t *)(block_cnt + k), vl);
                vint32m1_t vt = __riscv_vle32_v_i32m1((const int32_t *)(target_cnt + k), vl);
                vbool32_t neq = __riscv_vmsne_vv_i32m1_b32(vb, vt, vl);
                if (__riscv_vfirst_m_b32(neq, vl) >= 0) {
                    same = 0;
                    break;
                }
                k += (int)vl;
            }

            if (same) {
                matches++;
            }
        }
    }

    return matches;
}
