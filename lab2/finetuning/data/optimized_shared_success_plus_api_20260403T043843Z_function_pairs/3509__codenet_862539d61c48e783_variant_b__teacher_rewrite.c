/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3509
 * Dataset record id: teacher::codenet_862539d61c48e783_variant_b::grounded_direct_v1
 * sample_id: codenet_862539d61c48e783_variant_b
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
int sort_rows_and_accumulate_neighbors(const int *input, int *sorted, int *accum, int rows, int cols) {
    if (input == 0 || sorted == 0 || accum == 0 || rows <= 0 || cols <= 0) {
        return -1;
    }

    int total = rows * cols;
    for (int i = 0; i < total; ++i) {
        sorted[i] = input[i];
    }

    for (int r = 0; r < rows; ++r) {
        int base = r * cols;
        for (int pass = 0; pass < cols - 1; ++pass) {
            for (int c = 0; c < cols - 1 - pass; ++c) {
                int idx = base + c;
                if (sorted[idx] > sorted[idx + 1]) {
                    int tmp = sorted[idx];
                    sorted[idx] = sorted[idx + 1];
                    sorted[idx + 1] = tmp;
                }
            }
        }
    }

    for (int r = 0; r < rows; ++r) {
        int base = r * cols;
        for (int c = 0; c < cols - 1; ++c) {
            if (sorted[base + c] > sorted[base + c + 1]) {
                return -2;
            }
        }
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int idx = r * cols + c;
            int sum = sorted[idx];

            if (r > 0) {
                sum += sorted[(r - 1) * cols + c];
            }
            if (r + 1 < rows) {
                sum += sorted[(r + 1) * cols + c];
            }
            if (c > 0) {
                sum += sorted[r * cols + (c - 1)];
            }
            if (c + 1 < cols) {
                sum += sorted[r * cols + (c + 1)];
            }

            accum[idx] = sum;
        }
    }

    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int sort_rows_and_accumulate_neighbors(const int *input, int *sorted, int *accum, int rows, int cols)
{
    if (input == 0 || sorted == 0 || accum == 0 || rows <= 0 || cols <= 0) {
        return -1;
    }

    int total = rows * cols;
    for (int i = 0; i < total;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(total - i));
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(input + i), vl);
        __riscv_vse32_v_i32m1((int32_t *)(sorted + i), v, vl);
        i += (int)vl;
    }

    for (int r = 0; r < rows; ++r) {
        int base = r * cols;
        for (int pass = 0; pass < cols - 1; ++pass) {
            for (int c = 0; c < cols - 1 - pass; ++c) {
                int idx = base + c;
                if (sorted[idx] > sorted[idx + 1]) {
                    int tmp = sorted[idx];
                    sorted[idx] = sorted[idx + 1];
                    sorted[idx + 1] = tmp;
                }
            }
        }
    }

    for (int r = 0; r < rows; ++r) {
        int base = r * cols;
        for (int c = 0; c < cols - 1; ++c) {
            if (sorted[base + c] > sorted[base + c + 1]) {
                return -2;
            }
        }
    }

    for (int r = 0; r < rows; ++r) {
        int base = r * cols;
        const int *row = sorted + base;
        int *out = accum + base;
        const int *up = (r > 0) ? (row - cols) : (const int *)0;
        const int *down = (r + 1 < rows) ? (row + cols) : (const int *)0;

        int sum0 = row[0];
        if (up) sum0 += up[0];
        if (down) sum0 += down[0];
        if (cols > 1) sum0 += row[1];
        out[0] = sum0;

        if (cols > 2) {
            int c = 1;
            while (c < cols - 1) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));
                vint32m1_t vsum = __riscv_vle32_v_i32m1((const int32_t *)(row + c), vl);

                if (up) {
                    vint32m1_t vup = __riscv_vle32_v_i32m1((const int32_t *)(up + c), vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, vup, vl);
                }
                if (down) {
                    vint32m1_t vdown = __riscv_vle32_v_i32m1((const int32_t *)(down + c), vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, vdown, vl);
                }

                vint32m1_t vleft = __riscv_vle32_v_i32m1((const int32_t *)(row + c - 1), vl);
                vint32m1_t vright = __riscv_vle32_v_i32m1((const int32_t *)(row + c + 1), vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, vleft, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, vright, vl);

                __riscv_vse32_v_i32m1((int32_t *)(out + c), vsum, vl);
                c += (int)vl;
            }
        }

        if (cols > 1) {
            int sum_last = row[cols - 1];
            if (up) sum_last += up[cols - 1];
            if (down) sum_last += down[cols - 1];
            sum_last += row[cols - 2];
            out[cols - 1] = sum_last;
        }
    }

    return 0;
}
