/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0365
 * Dataset record id: teacher::codenet_0500ab09c7c07820_variant_b::grounded_direct_v1
 * sample_id: codenet_0500ab09c7c07820_variant_b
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
int staircase_search_patch_sum(const int *matrix, int rows, int cols, int target, int radius, long long *patch_sum)
{
    if (matrix == 0 || patch_sum == 0 || rows <= 0 || cols <= 0) {
        return -1;
    }

    if (radius < 0) {
        radius = 0;
    }

    int r = 0;
    int c = cols - 1;
    int prev_r = -1;
    int prev_c = -1;
    int found = 0;

    while (r < rows && c >= 0) {
        int cur = matrix[r * cols + c];
        if (cur == target) {
            found = 1;
            break;
        }

        prev_r = r;
        prev_c = c;

        if (target > cur) {
            r++;
        } else {
            c--;
        }
    }

    int center_r = found ? r : prev_r;
    int center_c = found ? c : prev_c;

    if (center_r < 0 || center_c < 0) {
        *patch_sum = 0;
        return 0;
    }

    int r0 = center_r - radius;
    int r1 = center_r + radius;
    int c0 = center_c - radius;
    int c1 = center_c + radius;

    if (r0 < 0) r0 = 0;
    if (c0 < 0) c0 = 0;
    if (r1 >= rows) r1 = rows - 1;
    if (c1 >= cols) c1 = cols - 1;

    long long sum = 0;
    int i = r0;
    while (i <= r1) {
        int j = c0;
        while (j <= c1) {
            sum += matrix[i * cols + j];
            j++;
        }
        i++;
    }

    *patch_sum = sum;
    return found;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int staircase_search_patch_sum(const int *matrix, int rows, int cols, int target, int radius, long long *patch_sum)
{
    if (matrix == 0 || patch_sum == 0 || rows <= 0 || cols <= 0) {
        return -1;
    }

    if (radius < 0) {
        radius = 0;
    }

    int r = 0;
    int c = cols - 1;
    int prev_r = -1;
    int prev_c = -1;
    int found = 0;

    while (r < rows && c >= 0) {
        int cur = matrix[r * cols + c];
        if (cur == target) {
            found = 1;
            break;
        }

        prev_r = r;
        prev_c = c;

        if (target > cur) {
            r++;
        } else {
            c--;
        }
    }

    int center_r = found ? r : prev_r;
    int center_c = found ? c : prev_c;

    if (center_r < 0 || center_c < 0) {
        *patch_sum = 0;
        return 0;
    }

    int r0 = center_r - radius;
    int r1 = center_r + radius;
    int c0 = center_c - radius;
    int c1 = center_c + radius;

    if (r0 < 0) r0 = 0;
    if (c0 < 0) c0 = 0;
    if (r1 >= rows) r1 = rows - 1;
    if (c1 >= cols) c1 = cols - 1;

    int width = c1 - c0 + 1;
    vint64m1_t vsum = __riscv_vmv_v_x_i64m1(0, 1);

    for (int i = r0; i <= r1; i++) {
        const int *row = matrix + (ptrdiff_t)i * cols + c0;
        int remaining = width;
        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
            vint32m1_t v = __riscv_vle32_v_i32m1(row, vl);
            vsum = __riscv_vwredsum_vs_i32m1_i64m1(v, vsum, vl);
            row += vl;
            remaining -= (int)vl;
        }
    }

    int64_t partial[1];
    __riscv_vse64_v_i64m1(partial, vsum, 1);
    long long sum = (long long)partial[0];

    *patch_sum = sum;
    return found;
}
