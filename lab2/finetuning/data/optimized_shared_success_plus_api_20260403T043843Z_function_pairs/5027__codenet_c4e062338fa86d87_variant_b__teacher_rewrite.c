/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5027
 * Dataset record id: teacher::codenet_c4e062338fa86d87_variant_b::grounded_direct_v1
 * sample_id: codenet_c4e062338fa86d87_variant_b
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
void sieve_like_neighborhood_accumulate(const int *matrix, int rows, int cols, int *survivor, int *neighbor_sum) {
    int total = rows * cols;
    int i = 0;

    while (i < total) {
        survivor[i] = matrix[i];
        i++;
    }

    i = 0;
    while (i < total) {
        int step = survivor[i];
        if (step > 1) {
            int del = i + step;
            while (del < total) {
                survivor[del] = 0;
                del += step;
            }
        }
        i++;
    }

    int r = 0;
    while (r < rows) {
        int c = 0;
        while (c < cols) {
            int sum = 0;
            int rr = r - 1;
            while (rr <= r + 1) {
                if (rr >= 0 && rr < rows) {
                    int cc = c - 1;
                    while (cc <= c + 1) {
                        if (cc >= 0 && cc < cols) {
                            sum += survivor[rr * cols + cc];
                        }
                        cc++;
                    }
                }
                rr++;
            }
            neighbor_sum[r * cols + c] = sum;
            c++;
        }
        r++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void sieve_like_neighborhood_accumulate(const int *matrix, int rows, int cols, int *survivor, int *neighbor_sum)
{
    int total = rows * cols;
    int i = 0;

    while (i < total) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(total - i));
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(matrix + i), vl);
        __riscv_vse32_v_i32m1((int32_t *)(survivor + i), v, vl);
        i += (int)vl;
    }

    i = 0;
    while (i < total) {
        int step = survivor[i];
        if (step > 1) {
            int del = i + step;
            while (del < total) {
                survivor[del] = 0;
                del += step;
            }
        }
        i++;
    }

    if (rows <= 0 || cols <= 0) {
        return;
    }

    if (rows < 3 || cols < 3) {
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                int sum = 0;
                for (int rr = r - 1; rr <= r + 1; ++rr) {
                    if (rr < 0 || rr >= rows) {
                        continue;
                    }
                    for (int cc = c - 1; cc <= c + 1; ++cc) {
                        if (cc < 0 || cc >= cols) {
                            continue;
                        }
                        sum += survivor[rr * cols + cc];
                    }
                }
                neighbor_sum[r * cols + c] = sum;
            }
        }
        return;
    }

    for (int r = 0; r < rows; ++r) {
        if (r == 0 || r == rows - 1) {
            for (int c = 0; c < cols; ++c) {
                int sum = 0;
                for (int rr = r - 1; rr <= r + 1; ++rr) {
                    if (rr < 0 || rr >= rows) {
                        continue;
                    }
                    for (int cc = c - 1; cc <= c + 1; ++cc) {
                        if (cc < 0 || cc >= cols) {
                            continue;
                        }
                        sum += survivor[rr * cols + cc];
                    }
                }
                neighbor_sum[r * cols + c] = sum;
            }
            continue;
        }

        int *out_row = neighbor_sum + r * cols;
        const int *row_prev = survivor + (r - 1) * cols;
        const int *row_cur = survivor + r * cols;
        const int *row_next = survivor + (r + 1) * cols;

        out_row[0] = row_prev[0] + row_prev[1] + row_cur[0] + row_cur[1] + row_next[0] + row_next[1];
        out_row[cols - 1] = row_prev[cols - 2] + row_prev[cols - 1] + row_cur[cols - 2] + row_cur[cols - 1] +
                            row_next[cols - 2] + row_next[cols - 1];

        for (int c = 1; c < cols - 1; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));

            vint32m1_t p0 = __riscv_vle32_v_i32m1((const int32_t *)(row_prev + (c - 1)), vl);
            vint32m1_t p1 = __riscv_vle32_v_i32m1((const int32_t *)(row_prev + c), vl);
            vint32m1_t p2 = __riscv_vle32_v_i32m1((const int32_t *)(row_prev + (c + 1)), vl);

            vint32m1_t m0 = __riscv_vle32_v_i32m1((const int32_t *)(row_cur + (c - 1)), vl);
            vint32m1_t m1 = __riscv_vle32_v_i32m1((const int32_t *)(row_cur + c), vl);
            vint32m1_t m2 = __riscv_vle32_v_i32m1((const int32_t *)(row_cur + (c + 1)), vl);

            vint32m1_t n0 = __riscv_vle32_v_i32m1((const int32_t *)(row_next + (c - 1)), vl);
            vint32m1_t n1 = __riscv_vle32_v_i32m1((const int32_t *)(row_next + c), vl);
            vint32m1_t n2 = __riscv_vle32_v_i32m1((const int32_t *)(row_next + (c + 1)), vl);

            vint32m1_t sum = __riscv_vadd_vv_i32m1(p0, p1, vl);
            sum = __riscv_vadd_vv_i32m1(sum, p2, vl);
            sum = __riscv_vadd_vv_i32m1(sum, m0, vl);
            sum = __riscv_vadd_vv_i32m1(sum, m1, vl);
            sum = __riscv_vadd_vv_i32m1(sum, m2, vl);
            sum = __riscv_vadd_vv_i32m1(sum, n0, vl);
            sum = __riscv_vadd_vv_i32m1(sum, n1, vl);
            sum = __riscv_vadd_vv_i32m1(sum, n2, vl);

            __riscv_vse32_v_i32m1((int32_t *)(out_row + c), sum, vl);
            c += (int)vl;
        }
    }
}
