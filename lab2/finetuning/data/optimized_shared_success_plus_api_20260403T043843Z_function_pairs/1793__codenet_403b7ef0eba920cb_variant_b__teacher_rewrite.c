/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1793
 * Dataset record id: teacher::codenet_403b7ef0eba920cb_variant_b::grounded_direct_v1
 * sample_id: codenet_403b7ef0eba920cb_variant_b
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
void parity_block_matrix_accumulate(int rows, int cols, const int input[rows][cols], int output[rows][cols]) {
    if (rows <= 0 || cols <= 0) {
        return;
    }

    int dp0 = 1;
    int dp1 = 2;

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; c += 2) {
            int acc = input[r][c] * dp0;
            if (r > 0) acc += input[r - 1][c];
            if (r + 1 < rows) acc += input[r + 1][c];
            if (c > 0) acc += input[r][c - 1];
            if (c + 1 < cols) acc += input[r][c + 1];
            output[r][c] = acc;
        }

        for (int c = 1; c < cols; c += 2) {
            int acc = input[r][c] * dp1;
            if (r > 0 && c > 0) acc += input[r - 1][c - 1];
            if (r > 0 && c + 1 < cols) acc += input[r - 1][c + 1];
            if (r + 1 < rows && c > 0) acc += input[r + 1][c - 1];
            if (r + 1 < rows && c + 1 < cols) acc += input[r + 1][c + 1];
            acc += output[r][c - 1];
            output[r][c] = acc;
        }
    }

    for (int c = 0; c < cols; ++c) {
        for (int r = 2; r < rows; r += 2) {
            output[r][c] += output[r - 2][c];
        }
        for (int r = 3; r < rows; r += 2) {
            output[r][c] += output[r - 2][c];
        }
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 2; c < cols; c += 2) {
            output[r][c] += output[r][c - 2];
        }
        for (int c = 3; c < cols; c += 2) {
            output[r][c] += output[r][c - 2];
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void parity_block_matrix_accumulate(int rows, int cols, const int input[rows][cols], int output[rows][cols])
{
    if (rows <= 0 || cols <= 0) {
        return;
    }

    const int dp0 = 1;
    const int dp1 = 2;

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; c += 2) {
            int acc = input[r][c] * dp0;
            if (r > 0)
                acc += input[r - 1][c];
            if (r + 1 < rows)
                acc += input[r + 1][c];
            if (c > 0)
                acc += input[r][c - 1];
            if (c + 1 < cols)
                acc += input[r][c + 1];
            output[r][c] = acc;
        }

        for (int c = 1; c < cols; c += 2) {
            int acc = input[r][c] * dp1;
            if (r > 0 && c > 0)
                acc += input[r - 1][c - 1];
            if (r > 0 && c + 1 < cols)
                acc += input[r - 1][c + 1];
            if (r + 1 < rows && c > 0)
                acc += input[r + 1][c - 1];
            if (r + 1 < rows && c + 1 < cols)
                acc += input[r + 1][c + 1];
            acc += output[r][c - 1];
            output[r][c] = acc;
        }
    }

    for (int r = 2; r < rows; ++r) {
        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t vcur = __riscv_vle32_v_i32m1((const int32_t *)&output[r][c], vl);
            vint32m1_t vprev = __riscv_vle32_v_i32m1((const int32_t *)&output[r - 2][c], vl);
            vcur = __riscv_vadd_vv_i32m1(vcur, vprev, vl);
            __riscv_vse32_v_i32m1((int32_t *)&output[r][c], vcur, vl);
            c += (int)vl;
        }
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 2; c < cols; c += 2) {
            output[r][c] += output[r][c - 2];
        }
        for (int c = 3; c < cols; c += 2) {
            output[r][c] += output[r][c - 2];
        }
    }
}
