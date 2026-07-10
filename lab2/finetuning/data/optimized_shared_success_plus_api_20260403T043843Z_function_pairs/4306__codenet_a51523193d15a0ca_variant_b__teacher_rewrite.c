/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4306
 * Dataset record id: teacher::codenet_a51523193d15a0ca_variant_b::grounded_direct_v1
 * sample_id: codenet_a51523193d15a0ca_variant_b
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
int count_block_2x2_sums(const int *matrix, int rows, int cols, int block_h, int block_w, int target) {
    if (matrix == 0 || rows < 2 || cols < 2 || block_h <= 0 || block_w <= 0) {
        return 0;
    }

    int count = 0;
    for (int bi = 0; bi < rows - 1; bi += block_h) {
        int i_end = bi + block_h;
        if (i_end > rows - 1) {
            i_end = rows - 1;
        }

        for (int bj = 0; bj < cols - 1; bj += block_w) {
            int j_end = bj + block_w;
            if (j_end > cols - 1) {
                j_end = cols - 1;
            }

            for (int i = bi; i < i_end; ++i) {
                const int *row0 = matrix + i * cols;
                const int *row1 = row0 + cols;
                for (int j = bj; j < j_end; ++j) {
                    int sum = row0[j] + row0[j + 1] + row1[j] + row1[j + 1];
                    if (sum == target) {
                        ++count;
                    }
                }
            }
        }
    }

    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_block_2x2_sums(const int *matrix, int rows, int cols, int block_h, int block_w, int target)
{
    if (matrix == 0 || rows < 2 || cols < 2 || block_h <= 0 || block_w <= 0) {
        return 0;
    }

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    const vuint32m1_t vzero_u32 = __riscv_vmv_v_x_u32m1(0, vlmax);

    int count = 0;
    for (int bi = 0; bi < rows - 1; bi += block_h) {
        int i_end = bi + block_h;
        if (i_end > rows - 1) {
            i_end = rows - 1;
        }

        for (int bj = 0; bj < cols - 1; bj += block_w) {
            int j_end = bj + block_w;
            if (j_end > cols - 1) {
                j_end = cols - 1;
            }

            for (int i = bi; i < i_end; ++i) {
                const int *row0 = matrix + i * cols;
                const int *row1 = row0 + cols;
                int j = bj;
                vuint32m1_t vcount_acc = vzero_u32;
                while (j < j_end) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(j_end - j));

                    vint32m1_t v0 = __riscv_vle32_v_i32m1(row0 + j, vl);
                    vint32m1_t v1 = __riscv_vle32_v_i32m1(row0 + j + 1, vl);
                    vint32m1_t v2 = __riscv_vle32_v_i32m1(row1 + j, vl);
                    vint32m1_t v3 = __riscv_vle32_v_i32m1(row1 + j + 1, vl);

                    vint32m1_t s01 = __riscv_vadd_vv_i32m1(v0, v1, vl);
                    vint32m1_t s23 = __riscv_vadd_vv_i32m1(v2, v3, vl);
                    vint32m1_t vsum = __riscv_vadd_vv_i32m1(s01, s23, vl);

                    vbool32_t m_hit = __riscv_vmseq_vx_i32m1_b32(vsum, target, vl);
                    vcount_acc = __riscv_vadd_vx_u32m1_m(m_hit, vcount_acc, 1u, vl);

                    j += (int)vl;
                }

                __riscv_vsetvl_e32m1(vlmax);
                vuint32m1_t vrow_sum = __riscv_vredsum_vs_u32m1_u32m1(vcount_acc, vzero_u32, vlmax);
                count += (int)__riscv_vmv_x_s_u32m1_u32(vrow_sum);
            }
        }
    }

    return count;
}
