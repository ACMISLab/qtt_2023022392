/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3231
 * Dataset record id: teacher::codenet_7a72faf42da90953_variant_b::grounded_direct_v1
 * sample_id: codenet_7a72faf42da90953_variant_b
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
int find_next_heavier_2x2_block(const int *matrix, int rows, int cols, int *result)
{
    int r, c, rr, cc, count = 0;

    if (!matrix || !result || rows <= 1 || cols <= 1) {
        return 0;
    }

    for (r = 0; r < rows; ++r) {
        for (c = 0; c < cols; ++c) {
            result[r * cols + c] = -1;
        }
    }

    for (r = 0; r < rows - 1; ++r) {
        for (c = 0; c < cols - 1; ++c) {
            int base_idx = r * cols + c;
            int base_sum = matrix[base_idx] + matrix[base_idx + 1]
                         + matrix[base_idx + cols] + matrix[base_idx + cols + 1];
            int found = 0;

            for (rr = r; rr < rows - 1 && !found; ++rr) {
                int start_c = (rr == r) ? (c + 1) : 0;
                for (cc = start_c; cc < cols - 1; ++cc) {
                    int idx = rr * cols + cc;
                    int cand_sum = matrix[idx] + matrix[idx + 1]
                                 + matrix[idx + cols] + matrix[idx + cols + 1];
                    if (cand_sum > base_sum) {
                        result[base_idx] = (rr - r) * cols + (cc - c);
                        ++count;
                        found = 1;
                        break;
                    }
                }
            }
        }
    }

    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int find_next_heavier_2x2_block(const int *matrix, int rows, int cols, int *result)
{
    int r, c, rr, count = 0;

    if (!matrix || !result || rows <= 1 || cols <= 1) {
        return 0;
    }

    {
        int total = rows * cols;
        int i = 0;
        while (i < total) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(total - i));
            vint32m1_t vneg1 = __riscv_vmv_v_x_i32m1(-1, vl);
            __riscv_vse32_v_i32m1((int32_t *)(result + i), vneg1, vl);
            i += (int)vl;
        }
    }

    for (r = 0; r < rows - 1; ++r) {
        for (c = 0; c < cols - 1; ++c) {
            int base_idx = r * cols + c;
            int base_sum = matrix[base_idx] + matrix[base_idx + 1]
                         + matrix[base_idx + cols] + matrix[base_idx + cols + 1];
            int found = 0;

            for (rr = r; rr < rows - 1 && !found; ++rr) {
                int start_c = (rr == r) ? (c + 1) : 0;
                int cc = start_c;
                int row0 = rr * cols;
                int row1 = row0 + cols;

                while (cc < cols - 1 && !found) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - cc));
                    vint32m1_t va = __riscv_vle32_v_i32m1((const int32_t *)(matrix + row0 + cc), vl);
                    vint32m1_t vb = __riscv_vle32_v_i32m1((const int32_t *)(matrix + row0 + cc + 1), vl);
                    vint32m1_t vc = __riscv_vle32_v_i32m1((const int32_t *)(matrix + row1 + cc), vl);
                    vint32m1_t vd = __riscv_vle32_v_i32m1((const int32_t *)(matrix + row1 + cc + 1), vl);
                    vint32m1_t vs = __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(va, vb, vl),
                                                          __riscv_vadd_vv_i32m1(vc, vd, vl), vl);

                    vbool32_t gt_mask = __riscv_vmsgt_vx_i32m1_b32(vs, base_sum, vl);
                    long first = __riscv_vfirst_m_b32(gt_mask, vl);
                    if (first >= 0) {
                        int hit_c = cc + (int)first;
                        result[base_idx] = (rr - r) * cols + (hit_c - c);
                        ++count;
                        found = 1;
                    }

                    cc += (int)vl;
                }
            }
        }
    }

    return count;
}
