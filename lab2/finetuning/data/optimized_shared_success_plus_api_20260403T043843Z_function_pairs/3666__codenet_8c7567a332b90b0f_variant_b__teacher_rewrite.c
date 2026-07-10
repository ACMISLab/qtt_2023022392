/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3666
 * Dataset record id: teacher::codenet_8c7567a332b90b0f_variant_b::grounded_direct_v1
 * sample_id: codenet_8c7567a332b90b0f_variant_b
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
void count_corner_quad_sums(const int grid[64][64], int rows, int cols, int target, int out[64][64]) {
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            out[r][c] = 0;
        }
    }

    for (int pivot_r = 0; pivot_r < rows; ++pivot_r) {
        for (int pivot_c = 0; pivot_c < cols; ++pivot_c) {
            int count = 0;
            for (int top = 0; top <= pivot_r; ++top) {
                for (int left = 0; left <= pivot_c; ++left) {
                    for (int bottom = pivot_r; bottom < rows; ++bottom) {
                        for (int right = pivot_c; right < cols; ++right) {
                            int sum = grid[top][left]
                                    + grid[top][right]
                                    + grid[bottom][left]
                                    + grid[bottom][right];
                            if (sum == target) {
                                count++;
                            }
                        }
                    }
                }
            }
            out[pivot_r][pivot_c] = count;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void count_corner_quad_sums(const int grid[64][64], int rows, int cols, int target, int out[64][64]) {
    for (int r = 0; r < rows; ++r) {
        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1((int32_t *)&out[r][c], vzero, vl);
            c += (int)vl;
        }
    }

    for (int pivot_r = 0; pivot_r < rows; ++pivot_r) {
        for (int pivot_c = 0; pivot_c < cols; ++pivot_c) {
            int count = 0;

            for (int top = 0; top <= pivot_r; ++top) {
                for (int left = 0; left <= pivot_c; ++left) {
                    for (int bottom = pivot_r; bottom < rows; ++bottom) {
                        int left_pair = grid[top][left] + grid[bottom][left];

                        const int remaining = cols - pivot_c;
                        const size_t vlmax = __riscv_vsetvl_e32m1((size_t)remaining);
                        const size_t vec_elems =
                            (vlmax == 0) ? 0 : ((size_t)remaining / vlmax) * vlmax;

                        const size_t vl = vlmax;
                        const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl);

                        int right = pivot_c;
                        for (size_t idx = 0; idx < vec_elems; idx += vlmax, right += (int)vlmax) {
                            const vint32m1_t vtop =
                                __riscv_vle32_v_i32m1((const int32_t *)&grid[top][right], vl);
                            const vint32m1_t vbottom =
                                __riscv_vle32_v_i32m1((const int32_t *)&grid[bottom][right], vl);
                            vint32m1_t vsum = __riscv_vadd_vv_i32m1(vtop, vbottom, vl);
                            vsum = __riscv_vadd_vx_i32m1(vsum, left_pair, vl);

                            const vbool32_t meq = __riscv_vmseq_vx_i32m1_b32(vsum, target, vl);
                            const vint32m1_t vmatch =
                                __riscv_vmerge_vxm_i32m1(vzero, 1, meq, vl);
                            vacc = __riscv_vadd_vv_i32m1(vacc, vmatch, vl);
                        }

                        const vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vl);
                        int32_t partial[1];
                        __riscv_vse32_v_i32m1(partial, vred, 1);
                        count += (int)partial[0];

                        for (; right < cols; ++right) {
                            int sum = left_pair + grid[top][right] + grid[bottom][right];
                            if (sum == target) {
                                ++count;
                            }
                        }
                    }
                }
            }

            out[pivot_r][pivot_c] = count;
        }
    }
}
