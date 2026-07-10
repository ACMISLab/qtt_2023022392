/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1357
 * Dataset record id: teacher::codenet_30ac977dde98af5c_variant_b::grounded_direct_v1
 * sample_id: codenet_30ac977dde98af5c_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
int thresholded_block_neighborhood_score(const int *matrix, int rows, int cols, int threshold, int radius)
{
    if (matrix == 0 || rows <= 0 || cols <= 0 || radius < 0) {
        return 0;
    }

    int score = 0;
    int row = 0;
    while (row < rows) {
        int l = 0;
        int r = cols - 1;
        int last = -1;
        while (l <= r) {
            int mid = l + (r - l) / 2;
            int value = matrix[row * cols + mid];
            if (value <= threshold) {
                last = mid;
                l = mid + 1;
            } else {
                r = mid - 1;
            }
        }

        int col = 0;
        while (col <= last) {
            int r0 = row - radius;
            int r1 = row + radius;
            int c0 = col - radius;
            int c1 = col + radius;

            if (r0 < 0) r0 = 0;
            if (c0 < 0) c0 = 0;
            if (r1 >= rows) r1 = rows - 1;
            if (c1 >= cols) c1 = cols - 1;

            int local_sum = 0;
            int local_count = 0;
            int rr = r0;
            while (rr <= r1) {
                int base = rr * cols;
                int cc = c0;
                while (cc <= c1) {
                    local_sum += matrix[base + cc];
                    local_count++;
                    cc++;
                }
                rr++;
            }

            score += local_sum / local_count;
            col++;
        }

        row++;
    }

    return score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int thresholded_block_neighborhood_score(const int *matrix, int rows, int cols, int threshold, int radius)
{
    if (matrix == 0 || rows <= 0 || cols <= 0 || radius < 0) {
        return 0;
    }

    const int32_t *mat = (const int32_t *)matrix;
    int score = 0;

    for (int row = 0; row < rows; row++) {
        int l = 0;
        int r = cols - 1;
        int last = -1;
        while (l <= r) {
            int mid = l + (r - l) / 2;
            int value = (int)mat[row * cols + mid];
            if (value <= threshold) {
                last = mid;
                l = mid + 1;
            } else {
                r = mid - 1;
            }
        }

        for (int col = 0; col <= last; col++) {
            int r0 = row - radius;
            int r1 = row + radius;
            int c0 = col - radius;
            int c1 = col + radius;

            if (r0 < 0) r0 = 0;
            if (c0 < 0) c0 = 0;
            if (r1 >= rows) r1 = rows - 1;
            if (c1 >= cols) c1 = cols - 1;

            int height = r1 - r0 + 1;
            int width = c1 - c0 + 1;
            int local_count = height * width;
            size_t vlmax = __riscv_vsetvl_e32m1((size_t)width);
            vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

            for (int rr = r0; rr <= r1; rr++) {
                const int32_t *p = mat + rr * cols + c0;
                int remaining = width;
                int off = 0;
                while (remaining > 0) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                    vint32m1_t v = __riscv_vle32_v_i32m1(p + off, vl);
                    vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
                    off += (int)vl;
                    remaining -= (int)vl;
                }
            }

            vint32m1_t z = __riscv_vmv_v_x_i32m1(0, vlmax);
            vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, z, vlmax);
            int32_t tmp;
            __riscv_vse32_v_i32m1(&tmp, red, 1);
            int local_sum = (int)tmp;

            score += local_sum / local_count;
        }
    }

    return score;
}
