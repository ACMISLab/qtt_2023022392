/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3686
 * Dataset record id: teacher::codenet_8d1fc7d7796450fc_variant_b::grounded_direct_v1
 * sample_id: codenet_8d1fc7d7796450fc_variant_b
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
int build_tiled_sieve_scores(const int *matrix, int rows, int cols, int tile_h, int tile_w, int *scores) {
    if (!matrix || !scores || rows <= 0 || cols <= 0 || tile_h <= 0 || tile_w <= 0) {
        return 0;
    }

    unsigned char active[rows * cols];
    for (int i = 0; i < rows * cols; ++i) {
        active[i] = (matrix[i] > 1) ? 1u : 0u;
    }

    for (int r = 0; r < rows; ++r) {
        int row_off = r * cols;
        for (int c = 0; c < cols; ++c) {
            int idx = row_off + c;
            int step = matrix[idx];
            if (active[idx] && step > 1) {
                for (int k = c + step; k < cols; k += step) {
                    active[row_off + k] = 0u;
                }
            }
        }
    }

    int out_rows = (rows + tile_h - 1) / tile_h;
    int out_cols = (cols + tile_w - 1) / tile_w;

    for (int br = 0; br < out_rows; ++br) {
        int r0 = br * tile_h;
        int r1 = r0 + tile_h;
        if (r1 > rows) r1 = rows;

        for (int bc = 0; bc < out_cols; ++bc) {
            int c0 = bc * tile_w;
            int c1 = c0 + tile_w;
            if (c1 > cols) c1 = cols;

            int sum = 0;
            for (int r = r0; r < r1; ++r) {
                int row_off = r * cols;
                for (int c = c0; c < c1; ++c) {
                    int idx = row_off + c;
                    if (active[idx]) {
                        sum += matrix[idx];
                    }
                }
            }
            scores[br * out_cols + bc] = sum;
        }
    }

    return out_rows * out_cols;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_tiled_sieve_scores(const int *matrix, int rows, int cols, int tile_h, int tile_w, int *scores)
{
    if (!matrix || !scores || rows <= 0 || cols <= 0 || tile_h <= 0 || tile_w <= 0) {
        return 0;
    }

    int total = rows * cols;
    unsigned char active[rows * cols];
    for (int i = 0; i < total; ++i) {
        active[i] = (matrix[i] > 1) ? 1u : 0u;
    }

    for (int r = 0; r < rows; ++r) {
        int row_off = r * cols;
        for (int c = 0; c < cols; ++c) {
            int idx = row_off + c;
            int step = matrix[idx];
            if (active[idx] && step > 1) {
                for (int k = c + step; k < cols; k += step) {
                    active[row_off + k] = 0u;
                }
            }
        }
    }

    int out_rows = (rows + tile_h - 1) / tile_h;
    int out_cols = (cols + tile_w - 1) / tile_w;

    for (int br = 0; br < out_rows; ++br) {
        int r0 = br * tile_h;
        int r1 = r0 + tile_h;
        if (r1 > rows) r1 = rows;

        for (int bc = 0; bc < out_cols; ++bc) {
            int c0 = bc * tile_w;
            int c1 = c0 + tile_w;
            if (c1 > cols) c1 = cols;

            int width = c1 - c0;
            size_t vlmax = __riscv_vsetvl_e32m4((size_t)width);
            vint32m4_t vacc = __riscv_vmv_v_x_i32m4(0, vlmax);
            for (int r = r0; r < r1; ++r) {
                int base = r * cols + c0;
                int off = 0;
                while (off < width) {
                    size_t vl = __riscv_vsetvl_e32m4((size_t)(width - off));
                    vuint8m1_t vact = __riscv_vle8_v_u8m1((const uint8_t *)(active + base + off), vl);
                    vbool8_t m = __riscv_vmsne_vx_u8m1_b8(vact, (uint8_t)0, vl);
                    vint32m4_t vmat = __riscv_vle32_v_i32m4((const int32_t *)(matrix + base + off), vl);
                    vacc = __riscv_vadd_vv_i32m4_m(m, vacc, vmat, vl);
                    off += (int)vl;
                }
            }
            vint32m1_t acc0 = __riscv_vmv_v_x_i32m1(0, 1);
            vint32m1_t red = __riscv_vredsum_vs_i32m4_i32m1(vacc, acc0, vlmax);
            int sum;
            __riscv_vse32_v_i32m1((int32_t *)&sum, red, 1);
            scores[br * out_cols + bc] = sum;
        }
    }

    return out_rows * out_cols;
}
