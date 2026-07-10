/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5436
 * Dataset record id: teacher::codenet_d8245e469bd0df11_variant_b::grounded_direct_v1
 * sample_id: codenet_d8245e469bd0df11_variant_b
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
long long blocked_neighborhood_min(const int *grid, int rows, int cols, int block_h, int block_w, long long *block_scores) {
    if (grid == 0 || block_scores == 0 || rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) {
        return 0;
    }

    int block_index = 0;
    int br = 0;
    long long best = 0;
    int has_value = 0;

    while (br < rows) {
        int bc = 0;
        int r_end = br + block_h;
        if (r_end > rows) {
            r_end = rows;
        }

        while (bc < cols) {
            int c_end = bc + block_w;
            if (c_end > cols) {
                c_end = cols;
            }

            long long block_acc = 0;
            int r = br;
            while (r < r_end) {
                int c = bc;
                while (c < c_end) {
                    long long neigh_sum = 0;
                    int rr = r - 1;
                    while (rr <= r + 1) {
                        if (rr >= br && rr < r_end) {
                            int cc = c - 1;
                            while (cc <= c + 1) {
                                if (cc >= bc && cc < c_end) {
                                    neigh_sum += (long long)grid[rr * cols + cc];
                                }
                                cc++;
                            }
                        }
                        rr++;
                    }
                    block_acc += neigh_sum - (long long)grid[r * cols + c];
                    c++;
                }
                r++;
            }

            block_scores[block_index] = block_acc;
            if (!has_value || block_acc < best) {
                best = block_acc;
                has_value = 1;
            }
            block_index++;
            bc += block_w;
        }

        br += block_h;
    }

    return best;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long blocked_neighborhood_min(const int *grid, int rows, int cols, int block_h, int block_w, long long *block_scores)
{
    if (grid == 0 || block_scores == 0 || rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) {
        return 0;
    }

    int block_index = 0;
    int br = 0;
    long long best = 0;
    int has_value = 0;

    while (br < rows) {
        int r_end = br + block_h;
        if (r_end > rows) {
            r_end = rows;
        }

        int bc = 0;
        while (bc < cols) {
            int c_end = bc + block_w;
            if (c_end > cols) {
                c_end = cols;
            }

            int width = c_end - bc;
            long long block_acc = 0;

            for (int r = br; r < r_end; ++r) {
                int row_base = r * cols;
                int rv = 0;
                if (r > br) {
                    rv++;
                }
                if (r + 1 < r_end) {
                    rv++;
                }

                if (width == 1) {
                    block_acc += (long long)grid[row_base + bc] * (long long)rv;
                } else {
                    int row_span = rv + 1;
                    long long edge_deg = (long long)(row_span * 2 - 1);
                    long long row_acc =
                        ((long long)grid[row_base + bc] +
                         (long long)grid[row_base + c_end - 1]) * edge_deg;

                    if (width > 2) {
                        const int *mid_ptr = grid + row_base + bc + 1;
                        size_t count = (size_t)(width - 2);
                        size_t vlmax = __riscv_vsetvl_e32m1(count);
                        vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);
                        size_t processed = 0;

                        while (processed + vlmax <= count) {
                            vint32m1_t v = __riscv_vle32_v_i32m1(mid_ptr + (ptrdiff_t)processed, vlmax);
                            vint64m2_t v64 = __riscv_vsext_vf2_i64m2(v, vlmax);
                            vacc = __riscv_vadd_vv_i64m2(vacc, v64, vlmax);
                            processed += vlmax;
                        }

                        long long mid_sum = 0;
                        while (processed < count) {
                            mid_sum += (long long)mid_ptr[processed];
                            processed += 1;
                        }

                        vint64m1_t v_zero = __riscv_vmv_v_x_i64m1(0, 1);
                        vint64m1_t v_sum = __riscv_vredsum_vs_i64m2_i64m1(vacc, v_zero, vlmax);
                        mid_sum += __riscv_vmv_x_s_i64m1_i64(v_sum);

                        long long mid_deg = (long long)(row_span * 3 - 1);
                        row_acc += mid_sum * mid_deg;
                    }

                    block_acc += row_acc;
                }
            }

            block_scores[block_index] = block_acc;
            if (!has_value || block_acc < best) {
                best = block_acc;
                has_value = 1;
            }

            block_index++;
            bc += block_w;
        }

        br += block_h;
    }

    return best;
}
