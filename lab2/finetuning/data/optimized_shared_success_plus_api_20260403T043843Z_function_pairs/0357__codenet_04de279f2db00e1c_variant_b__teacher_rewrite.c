/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0357
 * Dataset record id: teacher::codenet_04de279f2db00e1c_variant_b::grounded_direct_v1
 * sample_id: codenet_04de279f2db00e1c_variant_b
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
int max_neighborhood_band_score(const int *matrix, int rows, int cols) {
    if (matrix == 0 || rows <= 0 || cols <= 0) {
        return 0;
    }

    int max_score = matrix[0];
    int total = rows * cols;
    for (int i = 1; i < total; ++i) {
        if (matrix[i] > max_score) {
            max_score = matrix[i];
        }
    }

    if (rows < 3 || cols < 3) {
        return max_score;
    }

    for (int r = 1; r < rows - 1; ++r) {
        int running = 0;
        for (int c = 1; c < cols - 1; ++c) {
            int idx = r * cols + c;
            int local_sum =
                matrix[idx - cols - 1] + matrix[idx - cols] + matrix[idx - cols + 1] +
                matrix[idx - 1]       + matrix[idx]        + matrix[idx + 1] +
                matrix[idx + cols - 1] + matrix[idx + cols] + matrix[idx + cols + 1];

            if (running < 0) {
                running = 0;
            }
            running += local_sum;

            if (running > max_score) {
                max_score = running;
            }
        }
    }

    return max_score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int max_neighborhood_band_score(const int *matrix, int rows, int cols)
{
    if (matrix == 0 || rows <= 0 || cols <= 0) {
        return 0;
    }

    int max_score = matrix[0];
    int total = rows * cols;
    for (int i = 1; i < total; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(total - i));
        vint32m1_t v = __riscv_vle32_v_i32m1(matrix + i, vl);
        vint32m1_t acc0 = __riscv_vmv_v_x_i32m1(max_score, vl);
        vint32m1_t red = __riscv_vredmax_vs_i32m1_i32m1(v, acc0, vl);
        int partial[1];
        __riscv_vse32_v_i32m1(partial, red, 1);
        max_score = partial[0];
        i += (int)vl;
    }

    if (rows < 3 || cols < 3) {
        return max_score;
    }

    for (int r = 1; r < rows - 1; ++r) {
        const int *top = matrix + (ptrdiff_t)(r - 1) * (ptrdiff_t)cols;
        const int *mid = matrix + (ptrdiff_t)r * (ptrdiff_t)cols;
        const int *bot = matrix + (ptrdiff_t)(r + 1) * (ptrdiff_t)cols;
        int running = 0;
        for (int c = 1; c < cols - 1; ++c) {
            int local_sum = top[c - 1] + top[c] + top[c + 1] + mid[c - 1] + mid[c] + mid[c + 1] +
                            bot[c - 1] + bot[c] + bot[c + 1];
            if (running < 0) {
                running = 0;
            }
            running += local_sum;
            if (running > max_score) {
                max_score = running;
            }
        }
    }

    return max_score;
}
