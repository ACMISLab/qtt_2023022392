/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3912
 * Dataset record id: teacher::codenet_959accc60c4e7865_variant_b::grounded_direct_v1
 * sample_id: codenet_959accc60c4e7865_variant_b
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
void neighborhood_match_count(int rows, int cols, const int matrix[rows][cols], int target, int out[rows][cols]) {
    if (rows <= 0 || cols <= 0) {
        return;
    }

    int row_prefix[rows][cols];

    for (int r = 0; r < rows; ++r) {
        int running = 0;
        for (int c = 0; c < cols; ++c) {
            if (matrix[r][c] == target) {
                running += 1;
            }
            row_prefix[r][c] = running;
        }
    }

    for (int r = 0; r < rows; ++r) {
        int r0 = (r > 0) ? (r - 1) : r;
        int r1 = (r + 1 < rows) ? (r + 1) : r;

        for (int c = 0; c < cols; ++c) {
            int c0 = (c > 0) ? (c - 1) : c;
            int c1 = (c + 1 < cols) ? (c + 1) : c;
            int sum = 0;

            for (int rr = r0; rr <= r1; ++rr) {
                int right = row_prefix[rr][c1];
                int left = (c0 > 0) ? row_prefix[rr][c0 - 1] : 0;
                sum += right - left;
            }

            out[r][c] = sum;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void neighborhood_match_count(int rows, int cols, const int matrix[rows][cols], int target, int out[rows][cols])
{
    if (rows <= 0 || cols <= 0) {
        return;
    }

    int row_prefix[rows][cols];

    for (int r = 0; r < rows; ++r) {
        int running = 0;
        for (int c = 0; c < cols; ++c) {
            if (matrix[r][c] == target) {
                running += 1;
            }
            row_prefix[r][c] = running;
        }
    }

    for (int r = 0; r < rows; ++r) {
        int r0 = (r > 0) ? (r - 1) : r;
        int r1 = (r + 1 < rows) ? (r + 1) : r;

        {
            int c1 = (cols > 1) ? 1 : 0;
            int sum = 0;
            for (int rr = r0; rr <= r1; ++rr) {
                sum += row_prefix[rr][c1];
            }
            out[r][0] = sum;
        }

        if (cols > 1) {
            int c1 = (cols > 2) ? 2 : 1;
            int sum = 0;
            for (int rr = r0; rr <= r1; ++rr) {
                sum += row_prefix[rr][c1];
            }
            out[r][1] = sum;
        }

        int interior_end = cols - 2;
        int c = 2;
        while (c <= interior_end) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(interior_end - c + 1));
            vint32m1_t acc = __riscv_vmv_v_x_i32m1(0, vl);

            for (int rr = r0; rr <= r1; ++rr) {
                vint32m1_t right = __riscv_vle32_v_i32m1((const int32_t *)&row_prefix[rr][c + 1], vl);
                vint32m1_t left = __riscv_vle32_v_i32m1((const int32_t *)&row_prefix[rr][c - 2], vl);
                vint32m1_t diff = __riscv_vsub_vv_i32m1(right, left, vl);
                acc = __riscv_vadd_vv_i32m1(acc, diff, vl);
            }

            __riscv_vse32_v_i32m1((int32_t *)&out[r][c], acc, vl);
            c += (int)vl;
        }

        if (cols > 2) {
            int sum = 0;
            int c_last = cols - 1;
            for (int rr = r0; rr <= r1; ++rr) {
                int right = row_prefix[rr][c_last];
                int left = row_prefix[rr][c_last - 2];
                sum += right - left;
            }
            out[r][c_last] = sum;
        }
    }
}
