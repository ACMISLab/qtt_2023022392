/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0458
 * Dataset record id: teacher::codenet_0b48672ed77a9899_variant_b::grounded_direct_v1
 * sample_id: codenet_0b48672ed77a9899_variant_b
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
int count_nonoverlap_2x2_pair_sums(const int *matrix, int rows, int cols, int target_sum)
{
    if (matrix == 0 || rows < 2 || cols < 2) {
        return 0;
    }

    int block_cols = cols - 1;
    int block_count = (rows - 1) * block_cols;
    int count = 0;

    for (int i = 0; i < block_count; ++i) {
        int r1 = i / block_cols;
        int c1 = i % block_cols;
        int base1 = r1 * cols + c1;
        int sum1 = matrix[base1] + matrix[base1 + 1]
                 + matrix[base1 + cols] + matrix[base1 + cols + 1];

        for (int j = i + 1; j < block_count; ++j) {
            int r2 = j / block_cols;
            int c2 = j % block_cols;

            int separated_in_row = (r1 + 1 < r2) || (r2 + 1 < r1);
            int separated_in_col = (c1 + 1 < c2) || (c2 + 1 < c1);
            if (!separated_in_row && !separated_in_col) {
                continue;
            }

            int base2 = r2 * cols + c2;
            int sum2 = matrix[base2] + matrix[base2 + 1]
                     + matrix[base2 + cols] + matrix[base2 + cols + 1];

            if (sum1 + sum2 == target_sum) {
                ++count;
            }
        }
    }

    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_nonoverlap_2x2_pair_sums(const int *matrix, int rows, int cols, int target_sum)
{
    if (matrix == 0 || rows < 2 || cols < 2) {
        return 0;
    }

    int block_rows = rows - 1;
    int block_cols = cols - 1;
    int count = 0;

    for (int r1 = 0; r1 < block_rows; ++r1) {
        for (int c1 = 0; c1 < block_cols; ++c1) {
            int base1 = r1 * cols + c1;
            int sum1 = matrix[base1] + matrix[base1 + 1]
                     + matrix[base1 + cols] + matrix[base1 + cols + 1];
            int needed = target_sum - sum1;

            for (int r2 = r1; r2 < block_rows; ++r2) {
                int seg_count = 1;
                int seg0_start = 0;
                int seg0_end = block_cols;
                int seg1_start = 0;
                int seg1_end = 0;

                if (r2 == r1) {
                    seg0_start = c1 + 2;
                } else if (r2 == r1 + 1) {
                    seg_count = 2;
                    seg0_start = 0;
                    seg0_end = c1 - 1;
                    seg1_start = c1 + 2;
                    seg1_end = block_cols;
                }

                const int32_t *row0 = (const int32_t *)matrix + r2 * cols;
                const int32_t *row1 = row0 + cols;

                for (int seg = 0; seg < seg_count; ++seg) {
                    int c_start = (seg == 0) ? seg0_start : seg1_start;
                    int c_end = (seg == 0) ? seg0_end : seg1_end;

                    if (c_start < 0) {
                        c_start = 0;
                    }
                    if (c_end > block_cols) {
                        c_end = block_cols;
                    }
                    if (c_start >= c_end) {
                        continue;
                    }

                    int c2 = c_start;
                    while (c2 < c_end) {
                        size_t remaining = (size_t)(c_end - c2);
                        size_t vl = __riscv_vsetvl_e32m1(remaining);

                        vint32m1_t v00 = __riscv_vle32_v_i32m1(row0 + c2, vl);
                        vint32m1_t v01 = __riscv_vle32_v_i32m1(row0 + c2 + 1, vl);
                        vint32m1_t v10 = __riscv_vle32_v_i32m1(row1 + c2, vl);
                        vint32m1_t v11 = __riscv_vle32_v_i32m1(row1 + c2 + 1, vl);

                        vint32m1_t s0 = __riscv_vadd_vv_i32m1(v00, v01, vl);
                        vint32m1_t s1 = __riscv_vadd_vv_i32m1(v10, v11, vl);
                        vint32m1_t sum2v = __riscv_vadd_vv_i32m1(s0, s1, vl);

                        vbool32_t meq = __riscv_vmseq_vx_i32m1_b32(sum2v, needed, vl);
                        count += (int)__riscv_vcpop_m_b32(meq, vl);

                        c2 += (int)vl;
                    }
                }
            }
        }
    }

    return count;
}
