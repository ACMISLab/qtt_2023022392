/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4480
 * Dataset record id: teacher::codenet_acc65836744f1a27_variant_b::grounded_direct_v1
 * sample_id: codenet_acc65836744f1a27_variant_b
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
int accumulate_reverse_3x3_region(const int *grid, int rows, int cols,
                                  int start_row, int end_row,
                                  int start_col, int end_col,
                                  int *out_sum)
{
    if (!grid || !out_sum || rows <= 0 || cols <= 0) {
        return -1;
    }
    if (start_row < 0 || start_row >= rows || end_row < 0 || end_row >= rows ||
        start_col < 0 || start_col >= cols || end_col < 0 || end_col >= cols ||
        start_row < end_row || start_col < end_col) {
        return -1;
    }

    long long total = 0;
    for (int r = start_row; r >= end_row; --r) {
        for (int c = start_col; c >= end_col; --c) {
            int local = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int nr = r + dr;
                if (nr < 0 || nr >= rows) {
                    continue;
                }
                int row_base = nr * cols;
                for (int dc = -1; dc <= 1; ++dc) {
                    int nc = c + dc;
                    if (nc < 0 || nc >= cols) {
                        continue;
                    }
                    local += grid[row_base + nc];
                }
            }
            total += local;
        }
    }

    *out_sum = (int)total;
    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int accumulate_reverse_3x3_region(const int *grid, int rows, int cols, int start_row, int end_row, int start_col, int end_col, int *out_sum)
{
    if (!grid || !out_sum || rows <= 0 || cols <= 0) {
        return -1;
    }
    if (start_row < 0 || start_row >= rows || end_row < 0 || end_row >= rows ||
        start_col < 0 || start_col >= cols || end_col < 0 || end_col >= cols ||
        start_row < end_row || start_col < end_col) {
        return -1;
    }

    long long total = 0;
    size_t vlmax = __riscv_vsetvlmax_e64m2();

    for (int r = start_row; r >= end_row; --r) {
        int interior_lo = end_col < 1 ? 1 : end_col;
        int interior_hi = start_col > (cols - 2) ? (cols - 2) : start_col;

        if (interior_lo <= interior_hi) {
            for (int c = start_col; c > interior_hi; --c) {
                int local = 0;
                for (int dr = -1; dr <= 1; ++dr) {
                    int nr = r + dr;
                    if (nr < 0 || nr >= rows) {
                        continue;
                    }
                    int row_base = nr * cols;
                    for (int dc = -1; dc <= 1; ++dc) {
                        int nc = c + dc;
                        if (nc < 0 || nc >= cols) {
                            continue;
                        }
                        local += grid[row_base + nc];
                    }
                }
                total += local;
            }

            int c = interior_lo;
            int remaining = interior_hi - interior_lo + 1;
            vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);
            while (remaining > 0) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                vint32m1_t vlocal = __riscv_vmv_v_x_i32m1(0, vl);

                for (int dr = -1; dr <= 1; ++dr) {
                    int nr = r + dr;
                    if (nr < 0 || nr >= rows) {
                        continue;
                    }

                    const int *row_ptr = grid + nr * cols + c;
                    vint32m1_t vm1 = __riscv_vle32_v_i32m1((const int32_t *)(row_ptr - 1), vl);
                    vint32m1_t v0  = __riscv_vle32_v_i32m1((const int32_t *)(row_ptr), vl);
                    vint32m1_t vp1 = __riscv_vle32_v_i32m1((const int32_t *)(row_ptr + 1), vl);

                    vint32m1_t vs = __riscv_vadd_vv_i32m1(vm1, v0, vl);
                    vs = __riscv_vadd_vv_i32m1(vs, vp1, vl);
                    vlocal = __riscv_vadd_vv_i32m1(vlocal, vs, vl);
                }

                vint64m2_t vlocal64 = __riscv_vwadd_vx_i64m2(vlocal, 0, vl);
                vacc = __riscv_vadd_vv_i64m2_tu(vacc, vacc, vlocal64, vl);

                c += (int)vl;
                remaining -= (int)vl;
            }

            vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, 1);
            vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero, vlmax);
            int64_t red_buf[1];
            __riscv_vse64_v_i64m1(red_buf, vred, 1);
            total += (long long)red_buf[0];

            for (int c2 = interior_lo - 1; c2 >= end_col; --c2) {
                int local = 0;
                for (int dr = -1; dr <= 1; ++dr) {
                    int nr = r + dr;
                    if (nr < 0 || nr >= rows) {
                        continue;
                    }
                    int row_base = nr * cols;
                    for (int dc = -1; dc <= 1; ++dc) {
                        int nc = c2 + dc;
                        if (nc < 0 || nc >= cols) {
                            continue;
                        }
                        local += grid[row_base + nc];
                    }
                }
                total += local;
            }
        } else {
            for (int c = start_col; c >= end_col; --c) {
                int local = 0;
                for (int dr = -1; dr <= 1; ++dr) {
                    int nr = r + dr;
                    if (nr < 0 || nr >= rows) {
                        continue;
                    }
                    int row_base = nr * cols;
                    for (int dc = -1; dc <= 1; ++dc) {
                        int nc = c + dc;
                        if (nc < 0 || nc >= cols) {
                            continue;
                        }
                        local += grid[row_base + nc];
                    }
                }
                total += local;
            }
        }
    }

    *out_sum = (int)total;
    return 0;
}
