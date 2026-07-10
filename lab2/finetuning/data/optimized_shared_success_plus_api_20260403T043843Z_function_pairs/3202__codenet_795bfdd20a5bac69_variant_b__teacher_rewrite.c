/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3202
 * Dataset record id: teacher::codenet_795bfdd20a5bac69_variant_b::grounded_direct_v1
 * sample_id: codenet_795bfdd20a5bac69_variant_b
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
int refine_matrix_block(const int *input, int rows, int cols, int key, int *output)
{
    if (input == 0 || output == 0 || rows <= 0 || cols <= 0) {
        return -1;
    }

    int top = 0;
    int bottom = rows - 1;
    int left = 0;
    int right = cols - 1;
    int anchor_r = rows / 2;
    int anchor_c = cols / 2;

    while (top <= bottom && left <= right) {
        int mid_r = top + (bottom - top) / 2;
        int mid_c = left + (right - left) / 2;
        int pivot = input[mid_r * cols + mid_c];

        anchor_r = mid_r;
        anchor_c = mid_c;

        if (pivot > key) {
            if ((mid_c - left) >= (mid_r - top)) {
                right = mid_c - 1;
            } else {
                bottom = mid_r - 1;
            }
        } else if (pivot < key) {
            if ((right - mid_c) >= (bottom - mid_r)) {
                left = mid_c + 1;
            } else {
                top = mid_r + 1;
            }
        } else {
            break;
        }
    }

    int r0 = anchor_r - 2;
    int r1 = anchor_r + 2;
    int c0 = anchor_c - 2;
    int c1 = anchor_c + 2;

    if (r0 < 0) r0 = 0;
    if (c0 < 0) c0 = 0;
    if (r1 >= rows) r1 = rows - 1;
    if (c1 >= cols) c1 = cols - 1;

    int r = 0;
    while (r < rows) {
        int c = 0;
        while (c < cols) {
            int idx = r * cols + c;
            if (r >= r0 && r <= r1 && c >= c0 && c <= c1) {
                int sum = 0;
                int count = 0;
                int rr = r - 1;
                while (rr <= r + 1) {
                    int cc = c - 1;
                    while (cc <= c + 1) {
                        if (rr >= 0 && rr < rows && cc >= 0 && cc < cols) {
                            sum += input[rr * cols + cc];
                            count += 1;
                        }
                        cc += 1;
                    }
                    rr += 1;
                }
                output[idx] = sum / count;
            } else {
                output[idx] = input[idx];
            }
            c += 1;
        }
        r += 1;
    }

    return anchor_r * cols + anchor_c;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int refine_matrix_block(const int *input, int rows, int cols, int key, int *output)
{
    if (input == 0 || output == 0 || rows <= 0 || cols <= 0) {
        return -1;
    }

    int top = 0;
    int bottom = rows - 1;
    int left = 0;
    int right = cols - 1;
    int anchor_r = rows / 2;
    int anchor_c = cols / 2;

    while (top <= bottom && left <= right) {
        int mid_r = top + (bottom - top) / 2;
        int mid_c = left + (right - left) / 2;
        int pivot = input[mid_r * cols + mid_c];

        anchor_r = mid_r;
        anchor_c = mid_c;

        if (pivot > key) {
            if ((mid_c - left) >= (mid_r - top)) {
                right = mid_c - 1;
            } else {
                bottom = mid_r - 1;
            }
        } else if (pivot < key) {
            if ((right - mid_c) >= (bottom - mid_r)) {
                left = mid_c + 1;
            } else {
                top = mid_r + 1;
            }
        } else {
            break;
        }
    }

    int r0 = anchor_r - 2;
    int r1 = anchor_r + 2;
    int c0 = anchor_c - 2;
    int c1 = anchor_c + 2;

    if (r0 < 0) r0 = 0;
    if (c0 < 0) c0 = 0;
    if (r1 >= rows) r1 = rows - 1;
    if (c1 >= cols) c1 = cols - 1;

    size_t total = (size_t)rows * (size_t)cols;
    size_t off = 0;
    while (off < total) {
        size_t vl = __riscv_vsetvl_e32m8(total - off);
        vint32m8_t v = __riscv_vle32_v_i32m8((const int32_t *)(input + off), vl);
        __riscv_vse32_v_i32m8((int32_t *)(output + off), v, vl);
        off += vl;
    }

    for (int r = r0; r <= r1; ++r) {
        int row_base = r * cols;
        for (int c = c0; c <= c1; ++c) {
            int sum = 0;
            int count = 0;

            for (int rr = r - 1; rr <= r + 1; ++rr) {
                if ((unsigned)rr >= (unsigned)rows) continue;
                int rr_base = rr * cols;

                for (int cc = c - 1; cc <= c + 1; ++cc) {
                    if ((unsigned)cc >= (unsigned)cols) continue;
                    sum += input[rr_base + cc];
                    count += 1;
                }
            }

            output[row_base + c] = sum / count;
        }
    }

    return anchor_r * cols + anchor_c;
}
