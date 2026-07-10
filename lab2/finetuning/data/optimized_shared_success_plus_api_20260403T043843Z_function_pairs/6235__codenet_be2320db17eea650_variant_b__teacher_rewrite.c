/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6235
 * Dataset record id: teacher::codenet_be2320db17eea650_variant_b::whitelist_strict_v1
 * sample_id: codenet_be2320db17eea650_variant_b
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
long long count_block_mask_patterns(const int *matrix, int rows, int cols, int n, int s, int threshold) {
    if (matrix == 0 || rows < 4 || cols < 3 || n < 0 || n > 10) {
        return 0;
    }

    const int dr[10] = {0, 0, 0, 1, 1, 1, 2, 2, 2, 3};
    const int dc[10] = {0, 1, 2, 0, 1, 2, 0, 1, 2, 1};
    long long ret = 0;

    for (int r = 0; r <= rows - 4; ++r) {
        for (int c = 0; c <= cols - 3; ++c) {
            int cell[10];
            for (int i = 0; i < 10; ++i) {
                int rr = r + dr[i];
                int cc = c + dc[i];
                cell[i] = matrix[rr * cols + cc];
            }

            for (int mask = 0; mask < (1 << 10); ++mask) {
                int picked = 0;
                int index_sum = 0;
                int value_sum = 0;

                for (int i = 0; i < 10; ++i) {
                    if (mask & (1 << i)) {
                        ++picked;
                        index_sum += i;
                        value_sum += cell[i];
                    }
                }

                if (picked == n && index_sum == s && value_sum >= threshold) {
                    ++ret;
                }
            }
        }
    }

    return ret;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long count_block_mask_patterns(const int *matrix, int rows, int cols, int n, int s, int threshold)
{
    if (matrix == 0 || rows < 4 || cols < 3 || n < 0 || n > 10) {
        return 0;
    }
    static int tables_ready = 0;
    static int coeff[10][1024];
    static int picked_tbl[1024];
    static int index_sum_tbl[1024];

    if (!tables_ready) {
        for (int mask = 0; mask < 1024; ++mask) {
            int picked = 0;
            int index_sum = 0;
            for (int i = 0; i < 10; ++i) {
                int bit = (mask >> i) & 1;
                coeff[i][mask] = bit;
                picked += bit;
                if (bit) {
                    index_sum += i;
                }
            }
            picked_tbl[mask] = picked;
            index_sum_tbl[mask] = index_sum;
        }
        tables_ready = 1;
    }
    long long ret = 0;

    for (int r = 0; r <= rows - 4; ++r) {
        const int *row0 = matrix + (size_t)r * (size_t)cols;
        const int *row1 = row0 + cols;
        const int *row2 = row1 + cols;
        const int *row3 = row2 + cols;
        for (int c = 0; c <= cols - 3; ++c) {
            int cell[10];
            const int *b0 = row0 + c;
            const int *b1 = row1 + c;
            const int *b2 = row2 + c;
            const int *b3 = row3 + c;
            cell[0] = b0[0];
            cell[1] = b0[1];
            cell[2] = b0[2];
            cell[3] = b1[0];
            cell[4] = b1[1];
            cell[5] = b1[2];
            cell[6] = b2[0];
            cell[7] = b2[1];
            cell[8] = b2[2];
            cell[9] = b3[1];

            int base = 0;
            while (base < 1024) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(1024 - base));
                vint32m1_t v_sum = __riscv_vmv_v_x_i32m1(0, vl);

                for (int i = 0; i < 10; ++i) {
                    vint32m1_t v_coeff = __riscv_vle32_v_i32m1(&coeff[i][base], vl);
                    vint32m1_t v_term = __riscv_vmul_vx_i32m1(v_coeff, cell[i], vl);
                    v_sum = __riscv_vadd_vv_i32m1(v_sum, v_term, vl);
                }

                vint32m1_t v_picked = __riscv_vle32_v_i32m1(&picked_tbl[base], vl);
                vint32m1_t v_isum = __riscv_vle32_v_i32m1(&index_sum_tbl[base], vl);

                vbool32_t m_n = __riscv_vmseq_vx_i32m1_b32(v_picked, n, vl);
                vbool32_t m_s = __riscv_vmseq_vx_i32m1_b32(v_isum, s, vl);
                vbool32_t m_t = __riscv_vmsge_vx_i32m1_b32(v_sum, threshold, vl);
                vbool32_t m = __riscv_vmand_mm_b32(__riscv_vmand_mm_b32(m_n, m_s, vl), m_t, vl);
                ret += (long long)__riscv_vcpop_m_b32(m, vl);

                base += (int)vl;
            }
        }
    }

    return ret;
}
