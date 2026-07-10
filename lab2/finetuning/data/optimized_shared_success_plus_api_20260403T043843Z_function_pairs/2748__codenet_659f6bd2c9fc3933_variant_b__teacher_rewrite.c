/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2748
 * Dataset record id: teacher::codenet_659f6bd2c9fc3933_variant_b::grounded_direct_v1
 * sample_id: codenet_659f6bd2c9fc3933_variant_b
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
int evaluate_neighbor_rows(const int *matrix, const char *ops, int rows, int cols, int stride, int *out) {
    int r, c;
    const int max_cols = 256;

    if (!matrix || !out || rows <= 0 || cols <= 0 || stride < cols) {
        return -1;
    }
    if (cols > 1 && !ops) {
        return -1;
    }
    if (cols > max_cols) {
        return -2;
    }

    for (r = 0; r < rows; ++r) {
        int value_stack[256];
        char op_stack[256];
        int vtop = 0;
        int otop = 0;

        {
            int idx = r * stride;
            int t = matrix[idx];
            if (r > 0) t += matrix[(r - 1) * stride];
            if (r + 1 < rows) t += matrix[(r + 1) * stride];
            if (cols > 1) t += matrix[idx + 1];
            value_stack[vtop++] = t;
        }

        for (c = 1; c < cols; ++c) {
            char op = ops[r * (cols - 1) + (c - 1)];
            int p_cur = (op == '*' || op == '/') ? 2 : 1;

            while (otop > 0) {
                char top_op = op_stack[otop - 1];
                int p_top = (top_op == '*' || top_op == '/') ? 2 : 1;
                int lhs, rhs, res;

                if (p_top < p_cur) break;
                if (vtop < 2) return -3;

                rhs = value_stack[--vtop];
                lhs = value_stack[--vtop];
                --otop;

                if (top_op == '+') res = lhs + rhs;
                else if (top_op == '-') res = lhs - rhs;
                else if (top_op == '*') res = lhs * rhs;
                else if (rhs != 0) res = lhs / rhs;
                else res = 0;

                value_stack[vtop++] = res;
            }

            op_stack[otop++] = op;

            {
                int idx = r * stride + c;
                int t = matrix[idx];
                if (r > 0) t += matrix[(r - 1) * stride + c];
                if (r + 1 < rows) t += matrix[(r + 1) * stride + c];
                t += matrix[r * stride + c - 1];
                if (c + 1 < cols) t += matrix[r * stride + c + 1];
                value_stack[vtop++] = t;
            }
        }

        while (otop > 0) {
            char top_op;
            int lhs, rhs, res;

            if (vtop < 2) return -4;

            rhs = value_stack[--vtop];
            lhs = value_stack[--vtop];
            top_op = op_stack[--otop];

            if (top_op == '+') res = lhs + rhs;
            else if (top_op == '-') res = lhs - rhs;
            else if (top_op == '*') res = lhs * rhs;
            else if (rhs != 0) res = lhs / rhs;
            else res = 0;

            value_stack[vtop++] = res;
        }

        out[r] = value_stack[0];
    }

    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int evaluate_neighbor_rows(const int *matrix, const char *ops, int rows, int cols, int stride, int *out)
{
    int r, c;
    const int max_cols = 256;

    if (!matrix || !out || rows <= 0 || cols <= 0 || stride < cols) {
        return -1;
    }
    if (cols > 1 && !ops) {
        return -1;
    }
    if (cols > max_cols) {
        return -2;
    }

    for (r = 0; r < rows; ++r) {
        int value_stack[256];
        char op_stack[256];
        int neighbor_vals[256];
        int vtop = 0;
        int otop = 0;

        const int *row_cur = matrix + r * stride;
        const int *row_up = (r > 0) ? (matrix + (r - 1) * stride) : (const int *)0;
        const int *row_dn = (r + 1 < rows) ? (matrix + (r + 1) * stride) : (const int *)0;
        const char *ops_row = (cols > 1) ? (ops + r * (cols - 1)) : (const char *)0;

        c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t vcur = __riscv_vle32_v_i32m1(row_cur + c, vl);
            vint32m1_t vsum = vcur;
            if (row_up) {
                vint32m1_t vup = __riscv_vle32_v_i32m1(row_up + c, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, vup, vl);
            }
            if (row_dn) {
                vint32m1_t vdn = __riscv_vle32_v_i32m1(row_dn + c, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, vdn, vl);
            }
            __riscv_vse32_v_i32m1(neighbor_vals + c, vsum, vl);
            c += (int)vl;
        }

        if (cols > 1) {
            neighbor_vals[0] += row_cur[1];
            if (cols > 2) {
                int i = 1;
                while (i < cols - 1) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - i));
                    vint32m1_t vmid = __riscv_vle32_v_i32m1(neighbor_vals + i, vl);
                    vint32m1_t vleft = __riscv_vle32_v_i32m1(row_cur + (i - 1), vl);
                    vint32m1_t vright = __riscv_vle32_v_i32m1(row_cur + (i + 1), vl);
                    vint32m1_t vsum = __riscv_vadd_vv_i32m1(vmid, vleft, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, vright, vl);
                    __riscv_vse32_v_i32m1(neighbor_vals + i, vsum, vl);
                    i += (int)vl;
                }
            }
            neighbor_vals[cols - 1] += row_cur[cols - 2];
        }

        value_stack[vtop++] = neighbor_vals[0];

        for (c = 1; c < cols; ++c) {
            char op = ops_row[c - 1];
            int p_cur = (op == '*' || op == '/') ? 2 : 1;

            while (otop > 0) {
                char top_op = op_stack[otop - 1];
                int p_top = (top_op == '*' || top_op == '/') ? 2 : 1;
                int lhs, rhs, res;

                if (p_top < p_cur) break;
                if (vtop < 2) return -3;

                rhs = value_stack[--vtop];
                lhs = value_stack[--vtop];
                --otop;

                if (top_op == '+') res = lhs + rhs;
                else if (top_op == '-') res = lhs - rhs;
                else if (top_op == '*') res = lhs * rhs;
                else if (rhs != 0) res = lhs / rhs;
                else res = 0;

                value_stack[vtop++] = res;
            }

            op_stack[otop++] = op;
            value_stack[vtop++] = neighbor_vals[c];
        }

        while (otop > 0) {
            char top_op;
            int lhs, rhs, res;

            if (vtop < 2) return -4;

            rhs = value_stack[--vtop];
            lhs = value_stack[--vtop];
            top_op = op_stack[--otop];

            if (top_op == '+') res = lhs + rhs;
            else if (top_op == '-') res = lhs - rhs;
            else if (top_op == '*') res = lhs * rhs;
            else if (rhs != 0) res = lhs / rhs;
            else res = 0;

            value_stack[vtop++] = res;
        }

        out[r] = value_stack[0];
    }

    return 0;
}
