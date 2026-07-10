/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3983
 * Dataset record id: teacher::codenet_98a42ab76170b45f_variant_b::grounded_direct_v1
 * sample_id: codenet_98a42ab76170b45f_variant_b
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
int match_patch_rows_with_wildcard_tail(
    const int *image,
    int image_rows,
    int image_cols,
    const int *pattern,
    int pattern_rows,
    int pattern_cols,
    int top,
    int left,
    int wildcard
) {
    if (!image || !pattern) {
        return 0;
    }
    if (image_rows <= 0 || image_cols <= 0 || pattern_rows <= 0 || pattern_cols <= 0) {
        return 0;
    }
    if (top < 0 || left < 0 || top > image_rows || left > image_cols) {
        return 0;
    }
    if (left + pattern_cols > image_cols) {
        return 0;
    }

    int comparable_rows = image_rows - top;
    if (comparable_rows < 0) {
        comparable_rows = 0;
    }
    if (comparable_rows > pattern_rows) {
        comparable_rows = pattern_rows;
    }

    int n = comparable_rows * pattern_cols;
    int m = pattern_rows * pattern_cols;
    int pos1 = 0;
    int pos2 = 0;

    while (pos1 < n && pos2 < m) {
        int r = pos1 / pattern_cols;
        int c = pos1 - r * pattern_cols;
        const int *img_row = image + (top + r) * image_cols + left;
        int pv = pattern[pos2];

        if (pv != wildcard && pv != img_row[c]) {
            return 0;
        }

        pos1++;
        pos2++;
    }

    if (pos2 == m) {
        return 1;
    }

    if (pos1 == n) {
        while (pos2 < m && pattern[pos2] == wildcard) {
            pos2++;
        }
        return pos2 == m;
    }

    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int match_patch_rows_with_wildcard_tail(const int *image, int image_rows, int image_cols, const int *pattern, int pattern_rows, int pattern_cols, int top, int left, int wildcard)
{
    if (!image || !pattern) {
        return 0;
    }
    if (image_rows <= 0 || image_cols <= 0 || pattern_rows <= 0 || pattern_cols <= 0) {
        return 0;
    }
    if (top < 0 || left < 0 || top > image_rows || left > image_cols) {
        return 0;
    }
    if (left + pattern_cols > image_cols) {
        return 0;
    }

    int comparable_rows = image_rows - top;
    if (comparable_rows < 0) {
        comparable_rows = 0;
    }
    if (comparable_rows > pattern_rows) {
        comparable_rows = pattern_rows;
    }

    int n = comparable_rows * pattern_cols;
    int m = pattern_rows * pattern_cols;

    for (int r = 0; r < comparable_rows; ++r) {
        const int32_t *img_row = (const int32_t *)(image + (top + r) * image_cols + left);
        const int32_t *pat_row = (const int32_t *)(pattern + r * pattern_cols);

        int c = 0;
        while (c < pattern_cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(pattern_cols - c));
            vint32m1_t vimg = __riscv_vle32_v_i32m1(img_row + c, vl);
            vint32m1_t vpat = __riscv_vle32_v_i32m1(pat_row + c, vl);

            vbool32_t ne_wild = __riscv_vmsne_vx_i32m1_b32(vpat, wildcard, vl);
            vbool32_t ne_img = __riscv_vmsne_vv_i32m1_b32(vpat, vimg, vl);
            vbool32_t mismatch = __riscv_vmand_mm_b32(ne_wild, ne_img, vl);
            if (__riscv_vfirst_m_b32(mismatch, vl) >= 0) {
                return 0;
            }

            c += (int)vl;
        }
    }

    if (n == m) {
        return 1;
    }

    int pos2 = n;
    const int32_t *pat_tail = (const int32_t *)pattern;
    while (pos2 < m) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(m - pos2));
        vint32m1_t vpat = __riscv_vle32_v_i32m1(pat_tail + pos2, vl);
        vbool32_t mismatch = __riscv_vmsne_vx_i32m1_b32(vpat, wildcard, vl);
        if (__riscv_vfirst_m_b32(mismatch, vl) >= 0) {
            return 0;
        }
        pos2 += (int)vl;
    }

    return 1;
}
