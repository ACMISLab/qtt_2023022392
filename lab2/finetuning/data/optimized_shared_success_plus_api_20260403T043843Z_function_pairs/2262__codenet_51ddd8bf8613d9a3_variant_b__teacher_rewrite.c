/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2262
 * Dataset record id: teacher::codenet_51ddd8bf8613d9a3_variant_b::grounded_direct_v1
 * sample_id: codenet_51ddd8bf8613d9a3_variant_b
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
int find_two_2x2_blocks_sum(int rows, int cols, const int matrix[rows][cols], int target, int out[8]) {
    for (int i = 0; i < 8; ++i) {
        out[i] = -1;
    }
    if (rows < 2 || cols < 2) {
        return 0;
    }

    int prefix[rows + 1][cols + 1];
    for (int r = 0; r <= rows; ++r) {
        prefix[r][0] = 0;
    }
    for (int c = 0; c <= cols; ++c) {
        prefix[0][c] = 0;
    }
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            prefix[r + 1][c + 1] = prefix[r][c + 1] + prefix[r + 1][c] - prefix[r][c] + matrix[r][c];
        }
    }

    int block_cols = cols - 1;
    int block_count = (rows - 1) * block_cols;

    for (int a = 0; a < block_count; ++a) {
        int r1 = a / block_cols;
        int c1 = a % block_cols;
        int sum1 = prefix[r1 + 2][c1 + 2] - prefix[r1][c1 + 2] - prefix[r1 + 2][c1] + prefix[r1][c1];
        int need = target - sum1;

        for (int b = a + 1; b < block_count; ++b) {
            int r2 = b / block_cols;
            int c2 = b % block_cols;
            int overlap = !(r1 + 1 < r2 || r2 + 1 < r1 || c1 + 1 < c2 || c2 + 1 < c1);
            if (overlap) {
                continue;
            }

            int sum2 = prefix[r2 + 2][c2 + 2] - prefix[r2][c2 + 2] - prefix[r2 + 2][c2] + prefix[r2][c2];
            if (sum2 == need) {
                out[0] = r1;
                out[1] = c1;
                out[2] = r1 + 1;
                out[3] = c1 + 1;
                out[4] = r2;
                out[5] = c2;
                out[6] = r2 + 1;
                out[7] = c2 + 1;
                return 1;
            }
        }
    }

    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int find_two_2x2_blocks_sum(int rows, int cols, const int matrix[rows][cols], int target, int out[8])
{
    for (int i = 0; i < 8; ++i) {
        out[i] = -1;
    }
    if (rows < 2 || cols < 2) {
        return 0;
    }

    int prefix[rows + 1][cols + 1];
    for (int r = 0; r <= rows; ++r) {
        prefix[r][0] = 0;
    }
    for (int c = 0; c <= cols; ++c) {
        prefix[0][c] = 0;
    }
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            prefix[r + 1][c + 1] = prefix[r][c + 1] + prefix[r + 1][c] - prefix[r][c] + matrix[r][c];
        }
    }

    int block_cols = cols - 1;
    int block_count = (rows - 1) * block_cols;

    int block_sums[block_count];
    int block_r[block_count];
    int block_c[block_count];

    for (int r = 0; r < rows - 1; ++r) {
        int base = r * block_cols;
        for (int c = 0; c < block_cols; ++c) {
            int idx = base + c;
            block_r[idx] = r;
            block_c[idx] = c;
        }
    }

    for (int r = 0; r < rows - 1; ++r) {
        int base = r * block_cols;
        int c = 0;
        while (c < block_cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(block_cols - c));
            vint32m1_t p22 = __riscv_vle32_v_i32m1((const int32_t *)&prefix[r + 2][c + 2], vl);
            vint32m1_t p02 = __riscv_vle32_v_i32m1((const int32_t *)&prefix[r][c + 2], vl);
            vint32m1_t p20 = __riscv_vle32_v_i32m1((const int32_t *)&prefix[r + 2][c], vl);
            vint32m1_t p00 = __riscv_vle32_v_i32m1((const int32_t *)&prefix[r][c], vl);

            vint32m1_t sum = __riscv_vsub_vv_i32m1(p22, p02, vl);
            sum = __riscv_vsub_vv_i32m1(sum, p20, vl);
            sum = __riscv_vadd_vv_i32m1(sum, p00, vl);

            __riscv_vse32_v_i32m1((int32_t *)&block_sums[base + c], sum, vl);
            c += (int)vl;
        }
    }

    for (int a = 0; a < block_count; ++a) {
        int r1 = block_r[a];
        int c1 = block_c[a];
        int need = target - block_sums[a];

        int b = a + 1;
        while (b < block_count) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(block_count - b));

            vint32m1_t v_sum2 = __riscv_vle32_v_i32m1((const int32_t *)&block_sums[b], vl);
            vint32m1_t v_r2 = __riscv_vle32_v_i32m1((const int32_t *)&block_r[b], vl);
            vint32m1_t v_c2 = __riscv_vle32_v_i32m1((const int32_t *)&block_c[b], vl);

            vbool32_t m_eq = __riscv_vmseq_vx_i32m1_b32(v_sum2, need, vl);

            vbool32_t m_r2_lt_r1m1 = __riscv_vmslt_vx_i32m1_b32(v_r2, r1 - 1, vl);
            vbool32_t m_r2_ge_r1p2 = __riscv_vmnot_m_b32(__riscv_vmslt_vx_i32m1_b32(v_r2, r1 + 2, vl), vl);
            vbool32_t m_c2_lt_c1m1 = __riscv_vmslt_vx_i32m1_b32(v_c2, c1 - 1, vl);
            vbool32_t m_c2_ge_c1p2 = __riscv_vmnot_m_b32(__riscv_vmslt_vx_i32m1_b32(v_c2, c1 + 2, vl), vl);

            vbool32_t m_sep = __riscv_vmor_mm_b32(m_r2_lt_r1m1, m_r2_ge_r1p2, vl);
            m_sep = __riscv_vmor_mm_b32(m_sep, m_c2_lt_c1m1, vl);
            m_sep = __riscv_vmor_mm_b32(m_sep, m_c2_ge_c1p2, vl);

            vbool32_t m_match = __riscv_vmand_mm_b32(m_sep, m_eq, vl);
            long first = __riscv_vfirst_m_b32(m_match, vl);
            if (first >= 0) {
                int idx2 = b + (int)first;
                int r2 = block_r[idx2];
                int c2 = block_c[idx2];

                out[0] = r1;
                out[1] = c1;
                out[2] = r1 + 1;
                out[3] = c1 + 1;
                out[4] = r2;
                out[5] = c2;
                out[6] = r2 + 1;
                out[7] = c2 + 1;
                return 1;
            }

            b += (int)vl;
        }
    }

    return 0;
}
