/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3899
 * Dataset record id: teacher::codenet_951006d9c4acbe97_variant_b::grounded_direct_v1
 * sample_id: codenet_951006d9c4acbe97_variant_b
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
int locate_key_and_accumulate_patch(int rows, int cols, const int matrix[rows][cols], int key, int radius)
{
    if (rows <= 0 || cols <= 0 || radius < 0) {
        return -1;
    }

    int low = 0;
    int high = rows - 1;

    while (low <= high && key >= matrix[low][0] && key <= matrix[high][cols - 1]) {
        int row_low = matrix[low][0];
        int row_high = matrix[high][0];
        int guess_row;

        if (row_high != row_low) {
            long long num = (long long)(key - row_low) * (high - low);
            guess_row = low + (int)(num / (row_high - row_low));
        } else {
            guess_row = low + (high - low) / 2;
        }

        if (guess_row < low) {
            guess_row = low;
        } else if (guess_row > high) {
            guess_row = high;
        }

        int left = 0;
        int right = cols - 1;

        while (left <= right && key >= matrix[guess_row][left] && key <= matrix[guess_row][right]) {
            int a = matrix[guess_row][left];
            int b = matrix[guess_row][right];
            int pos;

            if (b != a) {
                long long num = (long long)(key - a) * (right - left);
                pos = left + (int)(num / (b - a));
            } else {
                pos = left + (right - left) / 2;
            }

            if (pos < left) {
                pos = left;
            } else if (pos > right) {
                pos = right;
            }

            int value = matrix[guess_row][pos];
            if (value < key) {
                left = pos + 1;
            } else if (value > key) {
                right = pos - 1;
            } else {
                int r0 = guess_row - radius;
                int r1 = guess_row + radius;
                int c0 = pos - radius;
                int c1 = pos + radius;

                if (r0 < 0) r0 = 0;
                if (c0 < 0) c0 = 0;
                if (r1 >= rows) r1 = rows - 1;
                if (c1 >= cols) c1 = cols - 1;

                int sum = 0;
                int r = r0;
                while (r <= r1) {
                    int c = c0;
                    while (c <= c1) {
                        sum += matrix[r][c];
                        c++;
                    }
                    r++;
                }
                return sum;
            }
        }

        if (key < matrix[guess_row][0]) {
            high = guess_row - 1;
        } else if (key > matrix[guess_row][cols - 1]) {
            low = guess_row + 1;
        } else {
            break;
        }
    }

    return -1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int locate_key_and_accumulate_patch(int rows, int cols, const int matrix[rows][cols], int key, int radius)
{
    if (rows <= 0 || cols <= 0 || radius < 0) {
        return -1;
    }

    int low = 0;
    int high = rows - 1;

    while (low <= high && key >= matrix[low][0] && key <= matrix[high][cols - 1]) {
        int row_low = matrix[low][0];
        int row_high = matrix[high][0];
        int guess_row;

        if (row_high != row_low) {
            long long num = (long long)(key - row_low) * (high - low);
            guess_row = low + (int)(num / (row_high - row_low));
        } else {
            guess_row = low + (high - low) / 2;
        }

        if (guess_row < low) {
            guess_row = low;
        } else if (guess_row > high) {
            guess_row = high;
        }

        int left = 0;
        int right = cols - 1;

        while (left <= right && key >= matrix[guess_row][left] && key <= matrix[guess_row][right]) {
            int a = matrix[guess_row][left];
            int b = matrix[guess_row][right];
            int pos;

            if (b != a) {
                long long num = (long long)(key - a) * (right - left);
                pos = left + (int)(num / (b - a));
            } else {
                pos = left + (right - left) / 2;
            }

            if (pos < left) {
                pos = left;
            } else if (pos > right) {
                pos = right;
            }

            int value = matrix[guess_row][pos];
            if (value < key) {
                left = pos + 1;
            } else if (value > key) {
                right = pos - 1;
            } else {
                int r0 = guess_row - radius;
                int r1 = guess_row + radius;
                int c0 = pos - radius;
                int c1 = pos + radius;

                if (r0 < 0) r0 = 0;
                if (c0 < 0) c0 = 0;
                if (r1 >= rows) r1 = rows - 1;
                if (c1 >= cols) c1 = cols - 1;

                int sum = 0;
                for (int r = r0; r <= r1; ++r) {
                    const int *p = &matrix[r][c0];
                    int remaining = c1 - c0 + 1;

                    size_t vlmax = __riscv_vsetvl_e32m8((size_t)remaining);
                    vint32m8_t vacc = __riscv_vmv_v_x_i32m8(0, vlmax);

                    int left_elems = remaining;
                    while (left_elems > 0) {
                        size_t vl = __riscv_vsetvl_e32m8((size_t)left_elems);
                        vint32m8_t v = __riscv_vle32_v_i32m8((const int32_t *)p, vl);
                        vacc = __riscv_vadd_vv_i32m8(vacc, v, vl);
                        p += (int)vl;
                        left_elems -= (int)vl;
                    }

                    vint32m1_t z = __riscv_vmv_v_x_i32m1(0, 1);
                    vint32m1_t red = __riscv_vredsum_vs_i32m8_i32m1(vacc, z, vlmax);
                    int32_t lane0 = 0;
                    __riscv_vse32_v_i32m1(&lane0, red, 1);
                    sum += (int)lane0;
                }
                return sum;
            }
        }

        if (key < matrix[guess_row][0]) {
            high = guess_row - 1;
        } else if (key > matrix[guess_row][cols - 1]) {
            low = guess_row + 1;
        } else {
            break;
        }
    }

    return -1;
}
