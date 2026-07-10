/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5289
 * Dataset record id: teacher::codenet_d243321414946c75_variant_b::grounded_direct_v1
 * sample_id: codenet_d243321414946c75_variant_b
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
int fuse_row_span_neighborhood(const int *matrix, int rows, int cols, int *result, int *stack_cols) {
    if (!matrix || !result || !stack_cols || rows <= 0 || cols <= 0) {
        return 0;
    }

    int r = 0;
    int written = 0;

    while (r < rows) {
        int top = -1;
        int c = 0;
        int row_base = r * cols;

        while (c < cols) {
            int idx = row_base + c;
            int current = matrix[idx];

            while (top >= 0) {
                int prev_col = stack_cols[top];
                int prev_value = matrix[row_base + prev_col];
                if (prev_value > current) {
                    break;
                }
                top--;
            }

            int span = (top < 0) ? (c + 1) : (c - stack_cols[top]);
            top++;
            stack_cols[top] = c;

            int acc = current;
            int cnt = 1;

            if (r > 0) {
                acc += matrix[idx - cols];
                cnt++;
            }
            if (c > 0) {
                acc += matrix[idx - 1];
                cnt++;
            }
            if (r > 0 && c + 1 < cols) {
                acc += matrix[idx - cols + 1];
                cnt++;
            }

            result[idx] = span + (acc / cnt);
            c++;
            written++;
        }

        r++;
    }

    return written;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int fuse_row_span_neighborhood(const int *matrix, int rows, int cols, int *result, int *stack_cols)
{
    if (!matrix || !result || !stack_cols || rows <= 0 || cols <= 0) {
        return 0;
    }

    int written = 0;

    for (int r = 0; r < rows; ++r) {
        int top = -1;
        const int row_base = r * cols;

        for (int c = 0; c < cols; ++c) {
            const int idx = row_base + c;
            const int current = matrix[idx];

            while (top >= 0) {
                int prev_col = stack_cols[top];
                if (matrix[row_base + prev_col] > current) {
                    break;
                }
                top--;
            }

            int span = (top < 0) ? (c + 1) : (c - stack_cols[top]);
            stack_cols[++top] = c;
            result[idx] = span;
            written++;
        }

        if (r == 0) {
            result[row_base] += matrix[row_base];

            int c = 1;
            while (c < cols) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));

                vint32m1_t vcur = __riscv_vle32_v_i32m1((const int32_t *)matrix + row_base + c, vl);
                vint32m1_t vleft = __riscv_vle32_v_i32m1((const int32_t *)matrix + row_base + c - 1, vl);
                vint32m1_t vacc = __riscv_vadd_vv_i32m1(vcur, vleft, vl);
                vint32m1_t vq = __riscv_vdiv_vx_i32m1(vacc, 2, vl);

                vint32m1_t vspan = __riscv_vle32_v_i32m1((const int32_t *)result + row_base + c, vl);
                vint32m1_t vres = __riscv_vadd_vv_i32m1(vspan, vq, vl);
                __riscv_vse32_v_i32m1((int32_t *)result + row_base + c, vres, vl);

                c += (int)vl;
            }
            continue;
        }

        {
            int idx0 = row_base;
            int acc0 = matrix[idx0] + matrix[idx0 - cols];
            int cnt0 = 2;
            if (cols > 1) {
                acc0 += matrix[idx0 - cols + 1];
                cnt0++;
            }
            result[idx0] += acc0 / cnt0;
        }

        if (cols > 2) {
            int c = 1;
            const int interior_end = cols - 1;
            while (c < interior_end) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(interior_end - c));

                vint32m1_t vcur = __riscv_vle32_v_i32m1((const int32_t *)matrix + row_base + c, vl);
                vint32m1_t vleft = __riscv_vle32_v_i32m1((const int32_t *)matrix + row_base + c - 1, vl);
                vint32m1_t vup = __riscv_vle32_v_i32m1((const int32_t *)matrix + row_base - cols + c, vl);
                vint32m1_t vupr = __riscv_vle32_v_i32m1((const int32_t *)matrix + row_base - cols + c + 1, vl);

                vint32m1_t vacc = __riscv_vadd_vv_i32m1(vcur, vleft, vl);
                vacc = __riscv_vadd_vv_i32m1(vacc, vup, vl);
                vacc = __riscv_vadd_vv_i32m1(vacc, vupr, vl);

                vint32m1_t vq = __riscv_vdiv_vx_i32m1(vacc, 4, vl);

                vint32m1_t vspan = __riscv_vle32_v_i32m1((const int32_t *)result + row_base + c, vl);
                vint32m1_t vres = __riscv_vadd_vv_i32m1(vspan, vq, vl);
                __riscv_vse32_v_i32m1((int32_t *)result + row_base + c, vres, vl);

                c += (int)vl;
            }
        }

        if (cols > 1) {
            int idx_last = row_base + cols - 1;
            int acc_last = matrix[idx_last] + matrix[idx_last - cols] + matrix[idx_last - 1];
            result[idx_last] += acc_last / 3;
        }
    }

    return written;
}
