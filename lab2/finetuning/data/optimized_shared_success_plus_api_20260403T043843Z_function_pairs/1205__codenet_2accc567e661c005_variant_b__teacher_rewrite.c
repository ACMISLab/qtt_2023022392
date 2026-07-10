/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1205
 * Dataset record id: teacher::codenet_2accc567e661c005_variant_b::grounded_direct_v1
 * sample_id: codenet_2accc567e661c005_variant_b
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
void sieve_style_neighborhood_accumulate(int rows, int cols, const int in[rows][cols], int out[rows][cols]) {
    if (rows <= 0 || cols <= 0) {
        return;
    }

    int total = rows * cols;

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            out[r][c] = 0;
        }
    }

    for (int idx = 2; idx <= total; ++idx) {
        int br = (idx - 1) / cols;
        int bc = (idx - 1) % cols;
        int base = in[br][bc];

        if (base <= 0) {
            continue;
        }

        out[br][bc] += base;

        for (int k = idx + idx; k <= total; k += idx) {
            int rr = (k - 1) / cols;
            int cc = (k - 1) % cols;

            int neighborhood = in[rr][cc];
            if (rr > 0) {
                neighborhood += in[rr - 1][cc];
            }
            if (rr + 1 < rows) {
                neighborhood += in[rr + 1][cc];
            }
            if (cc > 0) {
                neighborhood += in[rr][cc - 1];
            }
            if (cc + 1 < cols) {
                neighborhood += in[rr][cc + 1];
            }

            out[rr][cc] += base + neighborhood;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void sieve_style_neighborhood_accumulate(int rows, int cols, const int in[rows][cols], int out[rows][cols])
{
    if (rows <= 0 || cols <= 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1((int32_t *)&out[r][c], vzero, vl);
            c += (int)vl;
        }
    }

    int total = rows * cols;

    for (int idx = 2; idx <= total; ++idx) {
        int br = (idx - 1) / cols;
        int bc = (idx - 1) % cols;
        int base = in[br][bc];

        if (base <= 0) {
            continue;
        }

        out[br][bc] += base;

        for (int k = idx + idx; k <= total; k += idx) {
            int rr = (k - 1) / cols;
            int cc = (k - 1) % cols;

            int neighborhood = in[rr][cc];
            if (rr > 0) {
                neighborhood += in[rr - 1][cc];
            }
            if (rr + 1 < rows) {
                neighborhood += in[rr + 1][cc];
            }
            if (cc > 0) {
                neighborhood += in[rr][cc - 1];
            }
            if (cc + 1 < cols) {
                neighborhood += in[rr][cc + 1];
            }

            out[rr][cc] += base + neighborhood;
        }
    }
}
