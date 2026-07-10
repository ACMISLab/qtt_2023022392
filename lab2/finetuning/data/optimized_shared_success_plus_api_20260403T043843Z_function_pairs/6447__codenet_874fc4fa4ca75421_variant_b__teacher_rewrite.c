/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6447
 * Dataset record id: teacher::codenet_874fc4fa4ca75421_variant_b::profile_specialized_v1
 * sample_id: codenet_874fc4fa4ca75421_variant_b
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
void build_prime_influence_matrix(const unsigned char *is_composite, int max_n, int rows, int cols, int matrix[rows][cols]) {
    if (!is_composite || !matrix || max_n < 2 || rows <= 0 || cols <= 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            matrix[r][c] = 0;
        }
    }

    for (int p = 2; p <= max_n; ++p) {
        if (is_composite[p] == 0) {
            long long start = (long long)p * (long long)p;
            if (start > max_n) {
                continue;
            }

            int weight = (p & 3) + 1;
            for (long long m = start; m <= max_n; m += p) {
                int c = (int)(m % cols);
                int r = (int)((m / cols) % rows);

                matrix[r][c] += weight;
                if (r > 0) matrix[r - 1][c] += 1;
                if (r + 1 < rows) matrix[r + 1][c] += 1;
                if (c > 0) matrix[r][c - 1] += 1;
                if (c + 1 < cols) matrix[r][c + 1] += 1;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void build_prime_influence_matrix(const unsigned char *is_composite, int max_n, int rows, int cols, int matrix[rows][cols])
{
    if (!is_composite || !matrix || max_n < 2 || rows <= 0 || cols <= 0) {
        return;
    }

    {
        int32_t *mat = (int32_t *)&matrix[0][0];
        size_t total = (size_t)rows * (size_t)cols;
        size_t i = 0;
        while (i < total) {
            size_t vl = __riscv_vsetvl_e32m8(total - i);
            vint32m8_t vzero = __riscv_vmv_v_x_i32m8(0, vl);
            __riscv_vse32_v_i32m8(mat + i, vzero, vl);
            i += vl;
        }
    }

    int *mat = &matrix[0][0];
    long long rc = (long long)rows * (long long)cols;
    long long down_thresh = rc - (long long)cols;

    for (int p = 2; p <= max_n; ++p) {
        if (is_composite[p] == 0) {
            long long start = (long long)p * (long long)p;
            if (start > max_n) {
                continue;
            }

            int weight = (p & 3) + 1;
            long long idx = start % rc;
            long long step = (long long)p % rc;

            for (long long m = start; m <= max_n; m += p) {
                int r = (int)(idx / (long long)cols);
                int c = (int)(idx - (long long)r * (long long)cols);

                mat[idx] += weight;
                if (idx >= (long long)cols) mat[idx - cols] += 1;
                if (idx < down_thresh) mat[idx + cols] += 1;
                if (c > 0) mat[idx - 1] += 1;
                if (c + 1 < cols) mat[idx + 1] += 1;

                idx += step;
                if (idx >= rc) idx -= rc;
            }
        }
    }
}
