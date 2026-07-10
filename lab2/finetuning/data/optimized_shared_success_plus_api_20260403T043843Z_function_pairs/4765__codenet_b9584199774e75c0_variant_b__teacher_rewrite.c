/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4765
 * Dataset record id: teacher::codenet_b9584199774e75c0_variant_b::grounded_direct_v1
 * sample_id: codenet_b9584199774e75c0_variant_b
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
int run_weighted_neighborhood_2d(const int *src, int rows, int cols, int *dst, int *row_runs)
{
    if (!src || !dst || !row_runs || rows <= 0 || cols <= 0) {
        return 0;
    }

    int total_runs = 0;
    int r = 0;

    while (r < rows) {
        int c = 0;
        int runs_in_row = 0;

        while (c < cols) {
            int base = r * cols + c;
            int value = src[base];
            int count = 1;

            while (c + count < cols && src[base + count] == value) {
                count++;
            }

            int offset = 0;
            while (offset < count) {
                int x = c + offset;
                int sum = 0;

                int rr = r - 1;
                while (rr <= r + 1) {
                    int cc = x - 1;
                    while (cc <= x + 1) {
                        if (rr >= 0 && rr < rows && cc >= 0 && cc < cols) {
                            sum += src[rr * cols + cc];
                        }
                        cc++;
                    }
                    rr++;
                }

                dst[r * cols + x] = sum * count;
                offset++;
            }

            runs_in_row++;
            total_runs++;
            c += count;
        }

        row_runs[r] = runs_in_row;
        r++;
    }

    return total_runs;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int run_weighted_neighborhood_2d(const int *src, int rows, int cols, int *dst, int *row_runs)
{
    if (!src || !dst || !row_runs || rows <= 0 || cols <= 0) {
        return 0;
    }

    int total_runs = 0;
    int r = 0;

    while (r < rows) {
        int row_base = r * cols;
        const int *row_mid = src + row_base;
        const int *row_up = (r > 0) ? (row_mid - cols) : 0;
        const int *row_dn = (r + 1 < rows) ? (row_mid + cols) : 0;
        int *dst_row = dst + row_base;

        int c = 0;
        int runs_in_row = 0;

        while (c < cols) {
            int base = c;
            int value = row_mid[base];
            int count = 1;

            while (c + count < cols && row_mid[base + count] == value) {
                count++;
            }

            int run_start = c;
            int run_end = c + count;
            int interior_start = run_start < 1 ? 1 : run_start;
            int interior_end = run_end > (cols - 1) ? (cols - 1) : run_end;

            int x = run_start;
            while (x < interior_start) {
                int sum = 0;
                int rr = r - 1;
                while (rr <= r + 1) {
                    int cc = x - 1;
                    while (cc <= x + 1) {
                        if (rr >= 0 && rr < rows && cc >= 0 && cc < cols) {
                            sum += src[rr * cols + cc];
                        }
                        cc++;
                    }
                    rr++;
                }
                dst_row[x] = sum * count;
                x++;
            }

            x = interior_start;
            while (x < interior_end) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(interior_end - x));
                vint32m1_t v_sum = __riscv_vmv_v_x_i32m1(0, vl);

                if (row_up) {
                    const int32_t *row_ptr = (const int32_t *)(row_up + x);
                    vint32m1_t v_l = __riscv_vle32_v_i32m1(row_ptr - 1, vl);
                    vint32m1_t v_m = __riscv_vle32_v_i32m1(row_ptr, vl);
                    vint32m1_t v_r = __riscv_vle32_v_i32m1(row_ptr + 1, vl);
                    vint32m1_t v_row = __riscv_vadd_vv_i32m1(v_l, v_m, vl);
                    v_row = __riscv_vadd_vv_i32m1(v_row, v_r, vl);
                    v_sum = __riscv_vadd_vv_i32m1(v_sum, v_row, vl);
                }

                {
                    const int32_t *row_ptr = (const int32_t *)(row_mid + x);
                    vint32m1_t v_l = __riscv_vle32_v_i32m1(row_ptr - 1, vl);
                    vint32m1_t v_m = __riscv_vle32_v_i32m1(row_ptr, vl);
                    vint32m1_t v_r = __riscv_vle32_v_i32m1(row_ptr + 1, vl);
                    vint32m1_t v_row = __riscv_vadd_vv_i32m1(v_l, v_m, vl);
                    v_row = __riscv_vadd_vv_i32m1(v_row, v_r, vl);
                    v_sum = __riscv_vadd_vv_i32m1(v_sum, v_row, vl);
                }

                if (row_dn) {
                    const int32_t *row_ptr = (const int32_t *)(row_dn + x);
                    vint32m1_t v_l = __riscv_vle32_v_i32m1(row_ptr - 1, vl);
                    vint32m1_t v_m = __riscv_vle32_v_i32m1(row_ptr, vl);
                    vint32m1_t v_r = __riscv_vle32_v_i32m1(row_ptr + 1, vl);
                    vint32m1_t v_row = __riscv_vadd_vv_i32m1(v_l, v_m, vl);
                    v_row = __riscv_vadd_vv_i32m1(v_row, v_r, vl);
                    v_sum = __riscv_vadd_vv_i32m1(v_sum, v_row, vl);
                }

                vint32m1_t v_out = __riscv_vmul_vx_i32m1(v_sum, count, vl);
                __riscv_vse32_v_i32m1((int32_t *)(dst_row + x), v_out, vl);
                x += (int)vl;
            }

            x = interior_end;
            while (x < run_end) {
                int sum = 0;
                int rr = r - 1;
                while (rr <= r + 1) {
                    int cc = x - 1;
                    while (cc <= x + 1) {
                        if (rr >= 0 && rr < rows && cc >= 0 && cc < cols) {
                            sum += src[rr * cols + cc];
                        }
                        cc++;
                    }
                    rr++;
                }
                dst_row[x] = sum * count;
                x++;
            }

            runs_in_row++;
            total_runs++;
            c += count;
        }

        row_runs[r] = runs_in_row;
        r++;
    }

    return total_runs;
}
