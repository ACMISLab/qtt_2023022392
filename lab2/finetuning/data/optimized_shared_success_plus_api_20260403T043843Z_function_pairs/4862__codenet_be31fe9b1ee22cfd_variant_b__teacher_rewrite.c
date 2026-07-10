/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4862
 * Dataset record id: teacher::codenet_be31fe9b1ee22cfd_variant_b::grounded_direct_v1
 * sample_id: codenet_be31fe9b1ee22cfd_variant_b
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
void transform_matrix_with_next_greater(const int *input, int rows, int cols, int *output) {
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int base = input[r * cols + c];
            int next_greater = base;
            int found = 0;

            for (int k = c + 1; k < cols; ++k) {
                int v = input[r * cols + k];
                if (v > base) {
                    next_greater = v;
                    found = 1;
                    break;
                }
            }

            int r0 = (r > 0) ? (r - 1) : r;
            int r1 = (r + 1 < rows) ? (r + 1) : r;
            int c0 = (c > 0) ? (c - 1) : c;
            int c1 = (c + 1 < cols) ? (c + 1) : c;

            int neighborhood_sum = 0;
            int neighborhood_count = 0;
            for (int nr = r0; nr <= r1; ++nr) {
                const int *row_ptr = input + nr * cols;
                for (int nc = c0; nc <= c1; ++nc) {
                    neighborhood_sum += row_ptr[nc];
                    ++neighborhood_count;
                }
            }

            int local_avg = neighborhood_sum / neighborhood_count;
            if (found) {
                output[r * cols + c] = (next_greater - base) + local_avg;
            } else {
                output[r * cols + c] = local_avg - base;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void transform_matrix_with_next_greater(const int *input, int rows, int cols, int *output)
{
    if (rows <= 0 || cols <= 0) {
        return;
    }

    int next_val[cols];
    int found_arr[cols];
    int stack_idx[cols];

    for (int r = 0; r < rows; ++r) {
        const int *row_ptr = input + r * cols;
        int *out_row = output + r * cols;

        int top = -1;
        for (int c = cols - 1; c >= 0; --c) {
            int base = row_ptr[c];
            while (top >= 0 && row_ptr[stack_idx[top]] <= base) {
                --top;
            }
            if (top >= 0) {
                found_arr[c] = 1;
                next_val[c] = row_ptr[stack_idx[top]];
            } else {
                found_arr[c] = 0;
                next_val[c] = base;
            }
            stack_idx[++top] = c;
        }

        int r0 = (r > 0) ? (r - 1) : r;
        int r1 = (r + 1 < rows) ? (r + 1) : r;
        int row_count = r1 - r0 + 1;

        if (cols <= 2) {
            for (int c = 0; c < cols; ++c) {
                int c0 = (c > 0) ? (c - 1) : c;
                int c1 = (c + 1 < cols) ? (c + 1) : c;
                int neighborhood_sum = 0;
                int neighborhood_count = 0;
                for (int nr = r0; nr <= r1; ++nr) {
                    const int *nrow = input + nr * cols;
                    for (int nc = c0; nc <= c1; ++nc) {
                        neighborhood_sum += nrow[nc];
                        ++neighborhood_count;
                    }
                }
                int local_avg = neighborhood_sum / neighborhood_count;
                int base = row_ptr[c];
                if (found_arr[c]) {
                    out_row[c] = (next_val[c] - base) + local_avg;
                } else {
                    out_row[c] = local_avg - base;
                }
            }
            continue;
        }

        {
            int c = 0;
            int c0 = 0;
            int c1 = 1;
            int neighborhood_sum = 0;
            int neighborhood_count = 0;
            for (int nr = r0; nr <= r1; ++nr) {
                const int *nrow = input + nr * cols;
                for (int nc = c0; nc <= c1; ++nc) {
                    neighborhood_sum += nrow[nc];
                    ++neighborhood_count;
                }
            }
            int local_avg = neighborhood_sum / neighborhood_count;
            int base = row_ptr[c];
            if (found_arr[c]) {
                out_row[c] = (next_val[c] - base) + local_avg;
            } else {
                out_row[c] = local_avg - base;
            }
        }

        int c = 1;
        while (c < cols - 1) {
            size_t avl = (size_t)(cols - 1 - c);
            size_t vl = __riscv_vsetvl_e32m1(avl);

            vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vl);
            for (int nr = r0; nr <= r1; ++nr) {
                const int *nrow = input + nr * cols;
                vint32m1_t vleft = __riscv_vle32_v_i32m1(nrow + c - 1, vl);
                vint32m1_t vcenter = __riscv_vle32_v_i32m1(nrow + c, vl);
                vint32m1_t vright = __riscv_vle32_v_i32m1(nrow + c + 1, vl);
                vint32m1_t vtmp = __riscv_vadd_vv_i32m1(vleft, vcenter, vl);
                vtmp = __riscv_vadd_vv_i32m1(vtmp, vright, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, vtmp, vl);
            }

            int neighborhood_count = row_count * 3;
            vint32m1_t vavg = __riscv_vdiv_vx_i32m1(vsum, neighborhood_count, vl);
            vint32m1_t vbase = __riscv_vle32_v_i32m1(row_ptr + c, vl);
            vint32m1_t vnext = __riscv_vle32_v_i32m1(next_val + c, vl);
            vint32m1_t vdiff = __riscv_vsub_vv_i32m1(vnext, vbase, vl);
            vint32m1_t vout_found = __riscv_vadd_vv_i32m1(vavg, vdiff, vl);
            vint32m1_t vout_not = __riscv_vsub_vv_i32m1(vavg, vbase, vl);
            vint32m1_t vfound = __riscv_vle32_v_i32m1(found_arr + c, vl);
            vbool32_t mfound = __riscv_vmsne_vx_i32m1_b32(vfound, 0, vl);
            vint32m1_t vout = __riscv_vmerge_vvm_i32m1(vout_not, vout_found, mfound, vl);
            __riscv_vse32_v_i32m1(out_row + c, vout, vl);

            c += (int)vl;
        }

        {
            int c_last = cols - 1;
            int c0 = c_last - 1;
            int c1 = c_last;
            int neighborhood_sum = 0;
            int neighborhood_count = 0;
            for (int nr = r0; nr <= r1; ++nr) {
                const int *nrow = input + nr * cols;
                for (int nc = c0; nc <= c1; ++nc) {
                    neighborhood_sum += nrow[nc];
                    ++neighborhood_count;
                }
            }
            int local_avg = neighborhood_sum / neighborhood_count;
            int base = row_ptr[c_last];
            if (found_arr[c_last]) {
                out_row[c_last] = (next_val[c_last] - base) + local_avg;
            } else {
                out_row[c_last] = local_avg - base;
            }
        }
    }
}
