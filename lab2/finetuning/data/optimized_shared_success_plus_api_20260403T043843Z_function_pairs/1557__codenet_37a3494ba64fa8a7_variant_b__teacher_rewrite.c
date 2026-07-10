/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1557
 * Dataset record id: teacher::codenet_37a3494ba64fa8a7_variant_b::grounded_direct_v1
 * sample_id: codenet_37a3494ba64fa8a7_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
int block_falling_factorial_energy(const int *src, int rows, int cols, int tile_h, int tile_w, int r, long long *dst) {
    if (!src || !dst || rows <= 0 || cols <= 0 || tile_h <= 0 || tile_w <= 0 || r < 0) {
        return -1;
    }

    int out_rows = (rows + tile_h - 1) / tile_h;
    int out_cols = (cols + tile_w - 1) / tile_w;

    for (int tr = 0; tr < out_rows; ++tr) {
        int row_begin = tr * tile_h;
        int row_end = row_begin + tile_h;
        if (row_end > rows) {
            row_end = rows;
        }

        for (int tc = 0; tc < out_cols; ++tc) {
            int col_begin = tc * tile_w;
            int col_end = col_begin + tile_w;
            if (col_end > cols) {
                col_end = cols;
            }

            long long sum = 0;
            for (int i = row_begin; i < row_end; ++i) {
                int base = i * cols;
                for (int j = col_begin; j < col_end; ++j) {
                    int n = src[base + j];
                    long long term = 0;

                    if (r == 0) {
                        term = 1;
                    } else if (n >= r) {
                        term = 1;
                        for (int k = 0; k < r; ++k) {
                            term *= (long long)(n - k);
                        }
                    }

                    sum += term;
                }
            }

            dst[tr * out_cols + tc] = sum;
        }
    }

    return out_rows * out_cols;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int block_falling_factorial_energy(const int *src, int rows, int cols, int tile_h, int tile_w, int r, long long *dst)
{
    if (!src || !dst || rows <= 0 || cols <= 0 || tile_h <= 0 || tile_w <= 0 || r < 0) {
        return -1;
    }

    int out_rows = (rows + tile_h - 1) / tile_h;
    int out_cols = (cols + tile_w - 1) / tile_w;

    if (r == 0) {
        for (int tr = 0; tr < out_rows; ++tr) {
            int row_begin = tr * tile_h;
            int row_end = row_begin + tile_h;
            if (row_end > rows) row_end = rows;
            long long tile_rows = (long long)(row_end - row_begin);

            for (int tc = 0; tc < out_cols; ++tc) {
                int col_begin = tc * tile_w;
                int col_end = col_begin + tile_w;
                if (col_end > cols) col_end = cols;
                long long tile_cols = (long long)(col_end - col_begin);

                dst[tr * out_cols + tc] = tile_rows * tile_cols;
            }
        }

        return out_rows * out_cols;
    }

    const size_t vlmax = __riscv_vsetvlmax_e64m4();
    const vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, 1);

    for (int tr = 0; tr < out_rows; ++tr) {
        int row_begin = tr * tile_h;
        int row_end = row_begin + tile_h;
        if (row_end > rows) row_end = rows;

        for (int tc = 0; tc < out_cols; ++tc) {
            int col_begin = tc * tile_w;
            int col_end = col_begin + tile_w;
            if (col_end > cols) col_end = cols;

            vint64m4_t vacc = __riscv_vmv_v_x_i64m4(0, vlmax);

            for (int i = row_begin; i < row_end; ++i) {
                const int *row_ptr = src + (long long)i * (long long)cols + col_begin;
                int remaining = col_end - col_begin;
                int j = 0;

                while (j < remaining) {
                    size_t vl = __riscv_vsetvl_e32m2((size_t)(remaining - j));

                    vint32m2_t vn32 = __riscv_vle32_v_i32m2(row_ptr + j, vl);
                    vbool16_t m = __riscv_vmsge_vx_i32m2_b16(vn32, r, vl);

                    vint64m4_t vn64 = __riscv_vwadd_vx_i64m4(vn32, 0, vl);

                    vint64m4_t vterm = __riscv_vmv_v_x_i64m4(0, vl);
                    vterm = __riscv_vadd_vx_i64m4_m(m, vterm, 1, vl);

                    for (int k = 0; k < r; ++k) {
                        vint64m4_t vfactor = __riscv_vsub_vx_i64m4(vn64, (int64_t)k, vl);
                        vterm = __riscv_vmul_vv_i64m4_m(m, vterm, vfactor, vl);
                    }

                    vacc = __riscv_vadd_vv_i64m4_tu(vacc, vacc, vterm, vl);
                    j += (int)vl;
                }
            }

            vint64m1_t red = __riscv_vredsum_vs_i64m4_i64m1(vacc, vzero, vlmax);
            dst[tr * out_cols + tc] = (long long)__riscv_vmv_x_s_i64m1_i64(red);
        }
    }

    return out_rows * out_cols;
}
