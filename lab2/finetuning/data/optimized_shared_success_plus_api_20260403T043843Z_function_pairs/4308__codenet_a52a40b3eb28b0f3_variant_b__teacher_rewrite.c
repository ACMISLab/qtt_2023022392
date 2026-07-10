/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4308
 * Dataset record id: teacher::codenet_a52a40b3eb28b0f3_variant_b::grounded_direct_v1
 * sample_id: codenet_a52a40b3eb28b0f3_variant_b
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
int max_subrectangle_sum_scalar(const int *matrix, int rows, int cols, int *col_sum) {
    if (matrix == 0 || col_sum == 0 || rows <= 0 || cols <= 0) {
        return 0;
    }

    int best = 0;
    int best_elem = matrix[0];

    for (int r = 0; r < rows; ++r) {
        const int *row_ptr = matrix + r * cols;
        for (int c = 0; c < cols; ++c) {
            if (row_ptr[c] > best_elem) {
                best_elem = row_ptr[c];
            }
        }
    }

    for (int top = 0; top < rows; ++top) {
        for (int c = 0; c < cols; ++c) {
            col_sum[c] = 0;
        }

        for (int bottom = top; bottom < rows; ++bottom) {
            const int *row_ptr = matrix + bottom * cols;

            for (int c = 0; c < cols; ++c) {
                col_sum[c] += row_ptr[c];
            }

            int running = 0;
            for (int c = 0; c < cols; ++c) {
                running += col_sum[c];
                if (running < 0) {
                    running = 0;
                }
                if (running > best) {
                    best = running;
                }
            }
        }
    }

    if (best == 0 && best_elem < 0) {
        return best_elem;
    }
    return best;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int max_subrectangle_sum_scalar(const int *matrix, int rows, int cols, int *col_sum)
{
    if (matrix == 0 || col_sum == 0 || rows <= 0 || cols <= 0) {
        return 0;
    }

    int best = 0;
    int best_elem = matrix[0];

    {
        const int total = rows * cols;
        const size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
        vint32m1_t vmaxv = __riscv_vmv_v_x_i32m1(best_elem, vlmax);

        int idx = 0;
        while (idx < total) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(total - idx));
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(matrix + idx), vl);
            vmaxv = __riscv_vmax_vv_i32m1(vmaxv, v, vl);
            idx += (int)vl;
        }

        __riscv_vsetvl_e32m1(vlmax);
        vint32m1_t vinit = __riscv_vmv_v_x_i32m1(best_elem, vlmax);
        vint32m1_t vres = __riscv_vredmax_vs_i32m1_i32m1(vmaxv, vinit, vlmax);
        best_elem = __riscv_vmv_x_s_i32m1_i32(vres);
    }

    for (int top = 0; top < rows; ++top) {
        int remaining_zero = cols;
        int *sum_ptr_zero = col_sum;
        while (remaining_zero > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining_zero);
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1((int32_t *)sum_ptr_zero, vz, vl);
            sum_ptr_zero += vl;
            remaining_zero -= (int)vl;
        }

        for (int bottom = top; bottom < rows; ++bottom) {
            const int *row_ptr = matrix + bottom * cols;

            int remaining_add = cols;
            const int *row_add_ptr = row_ptr;
            int *sum_add_ptr = col_sum;
            while (remaining_add > 0) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)remaining_add);
                vint32m1_t vrow = __riscv_vle32_v_i32m1((const int32_t *)row_add_ptr, vl);
                vint32m1_t vsum = __riscv_vle32_v_i32m1((const int32_t *)sum_add_ptr, vl);
                vint32m1_t vnew = __riscv_vadd_vv_i32m1(vsum, vrow, vl);
                __riscv_vse32_v_i32m1((int32_t *)sum_add_ptr, vnew, vl);
                row_add_ptr += vl;
                sum_add_ptr += vl;
                remaining_add -= (int)vl;
            }

            int running = 0;
            for (int c = 0; c < cols; ++c) {
                running += col_sum[c];
                if (running < 0) {
                    running = 0;
                }
                if (running > best) {
                    best = running;
                }
            }
        }
    }

    if (best == 0 && best_elem < 0) {
        return best_elem;
    }
    return best;
}
