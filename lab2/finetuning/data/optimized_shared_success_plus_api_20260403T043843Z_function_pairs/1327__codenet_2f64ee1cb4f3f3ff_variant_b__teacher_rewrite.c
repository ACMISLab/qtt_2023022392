/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1327
 * Dataset record id: teacher::codenet_2f64ee1cb4f3f3ff_variant_b::grounded_direct_v1
 * sample_id: codenet_2f64ee1cb4f3f3ff_variant_b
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
int count_blocked_neighborhood_sum(const int *matrix, int rows, int cols, int block_h, int block_w, int target) {
    int br, bc, r, c, dr, dc;
    int hits = 0;

    if (matrix == 0 || rows < 3 || cols < 3 || block_h <= 0 || block_w <= 0) {
        return 0;
    }

    for (br = 1; br < rows - 1; br += block_h) {
        int r_end = br + block_h;
        if (r_end > rows - 1) {
            r_end = rows - 1;
        }

        for (bc = 1; bc < cols - 1; bc += block_w) {
            int c_end = bc + block_w;
            if (c_end > cols - 1) {
                c_end = cols - 1;
            }

            for (r = br; r < r_end; ++r) {
                for (c = bc; c < c_end; ++c) {
                    int neighborhood_sum = 0;

                    for (dr = -1; dr <= 1; ++dr) {
                        int row_base = (r + dr) * cols + c;
                        for (dc = -1; dc <= 1; ++dc) {
                            neighborhood_sum += matrix[row_base + dc];
                        }
                    }

                    if (neighborhood_sum == target) {
                        ++hits;
                    }
                }
            }
        }
    }

    return hits;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_blocked_neighborhood_sum(const int *matrix, int rows, int cols, int block_h, int block_w, int target)
{
    if (matrix == 0 || rows < 3 || cols < 3 || block_h <= 0 || block_w <= 0) {
        return 0;
    }

    size_t vl = __riscv_vsetvl_e32m1((size_t)64);
    if (vl < 2) {
        int hits = 0;
        for (int br = 1; br < rows - 1; br += block_h) {
            int r_end = br + block_h;
            if (r_end > rows - 1) r_end = rows - 1;

            for (int bc = 1; bc < cols - 1; bc += block_w) {
                int c_end = bc + block_w;
                if (c_end > cols - 1) c_end = cols - 1;

                for (int r = br; r < r_end; ++r) {
                    const int *row0 = matrix + (r - 1) * cols;
                    const int *row1 = matrix + (r + 0) * cols;
                    const int *row2 = matrix + (r + 1) * cols;

                    for (int c = bc; c < c_end; ++c) {
                        int i0 = c - 1;
                        int sum = 0;
                        sum += row0[i0 + 0];
                        sum += row0[i0 + 1];
                        sum += row0[i0 + 2];
                        sum += row1[i0 + 0];
                        sum += row1[i0 + 1];
                        sum += row1[i0 + 2];
                        sum += row2[i0 + 0];
                        sum += row2[i0 + 1];
                        sum += row2[i0 + 2];
                        if (sum == target) ++hits;
                    }
                }
            }
        }
        return hits;
    }

    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
    vint32m1_t hit_acc = vzero;
    int hits_scalar = 0;

    for (int br = 1; br < rows - 1; br += block_h) {
        int r_end = br + block_h;
        if (r_end > rows - 1) r_end = rows - 1;

        for (int bc = 1; bc < cols - 1; bc += block_w) {
            int c_end = bc + block_w;
            if (c_end > cols - 1) c_end = cols - 1;

            for (int r = br; r < r_end; ++r) {
                int c = bc;
                while (c + (int)vl <= c_end) {
                    size_t vl_u = vl;

                    const int32_t *base0 = (const int32_t *)matrix + (r - 1) * cols + (c - 1);
                    const int32_t *base1 = (const int32_t *)matrix + (r + 0) * cols + (c - 1);
                    const int32_t *base2 = (const int32_t *)matrix + (r + 1) * cols + (c - 1);

                    vint32m1_t sum = __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(__riscv_vle32_v_i32m1(base0 + 0, vl_u), __riscv_vle32_v_i32m1(base0 + 1, vl_u), vl_u),
                                                         __riscv_vle32_v_i32m1(base0 + 2, vl_u), vl_u);
                    sum = __riscv_vadd_vv_i32m1(sum, __riscv_vle32_v_i32m1(base1 + 0, vl_u), vl_u);
                    sum = __riscv_vadd_vv_i32m1(sum, __riscv_vle32_v_i32m1(base1 + 1, vl_u), vl_u);
                    sum = __riscv_vadd_vv_i32m1(sum, __riscv_vle32_v_i32m1(base1 + 2, vl_u), vl_u);
                    sum = __riscv_vadd_vv_i32m1(sum, __riscv_vle32_v_i32m1(base2 + 0, vl_u), vl_u);
                    sum = __riscv_vadd_vv_i32m1(sum, __riscv_vle32_v_i32m1(base2 + 1, vl_u), vl_u);
                    sum = __riscv_vadd_vv_i32m1(sum, __riscv_vle32_v_i32m1(base2 + 2, vl_u), vl_u);

                    vbool32_t eq = __riscv_vmseq_vx_i32m1_b32(sum, (int32_t)target, vl_u);
                    hit_acc = __riscv_vadd_vv_i32m1(hit_acc, __riscv_vmerge_vxm_i32m1(vzero, 1, eq, vl_u), vl_u);

                    c += (int)vl_u;
                }

                const int *row0 = matrix + (r - 1) * cols;
                const int *row1 = matrix + (r + 0) * cols;
                const int *row2 = matrix + (r + 1) * cols;
                for (; c < c_end; ++c) {
                    int i0 = c - 1;
                    int sum = 0;
                    sum += row0[i0 + 0];
                    sum += row0[i0 + 1];
                    sum += row0[i0 + 2];
                    sum += row1[i0 + 0];
                    sum += row1[i0 + 1];
                    sum += row1[i0 + 2];
                    sum += row2[i0 + 0];
                    sum += row2[i0 + 1];
                    sum += row2[i0 + 2];
                    if (sum == target) ++hits_scalar;
                }
            }
        }
    }

    int32_t tmp = 0;
    __riscv_vse32_v_i32m1(&tmp, __riscv_vredsum_vs_i32m1_i32m1(hit_acc, vzero, vl), (size_t)1);
    return (int)tmp + hits_scalar;
}
