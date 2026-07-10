/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6765
 * Dataset record id: teacher::codenet_433a87485454ecbd_variant_b::grounded_direct_v1
 * sample_id: codenet_433a87485454ecbd_variant_b
 * split: val
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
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
unsigned long long count_block_subset_matches(
    int rows,
    int cols,
    const int matrix[rows][cols],
    int block_rows,
    int block_cols,
    int target_sum
) {
    if (rows <= 0 || cols <= 0 || block_rows <= 0 || block_cols <= 0) {
        return 0;
    }
    if (block_rows > rows || block_cols > cols) {
        return 0;
    }

    int block_size = block_rows * block_cols;
    if (block_size <= 0 || block_size > 20) {
        return 0;
    }

    unsigned long long match_count = 0;
    int block[20];

    for (int r = 0; r <= rows - block_rows; ++r) {
        for (int c = 0; c <= cols - block_cols; ++c) {
            int idx = 0;
            for (int br = 0; br < block_rows; ++br) {
                for (int bc = 0; bc < block_cols; ++bc) {
                    block[idx++] = matrix[r + br][c + bc];
                }
            }

            int subset_limit = 1 << block_size;
            for (int mask = 1; mask < subset_limit; ++mask) {
                int sum = 0;
                for (int k = 0; k < block_size; ++k) {
                    if (mask & (1 << k)) {
                        sum += block[k];
                    }
                }
                if (sum == target_sum) {
                    ++match_count;
                }
            }
        }
    }

    return match_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
unsigned long long count_block_subset_matches(int rows, int cols, const int matrix[rows][cols], int block_rows, int block_cols, int target_sum)
{
    if (rows <= 0 || cols <= 0 || block_rows <= 0 || block_cols <= 0) {
        return 0;
    }
    if (block_rows > rows || block_cols > cols) {
        return 0;
    }

    int block_size = block_rows * block_cols;
    if (block_size <= 0 || block_size > 20) {
        return 0;
    }

    unsigned long long match_count = 0;
    int block[20];

    for (int r = 0; r <= rows - block_rows; ++r) {
        for (int c = 0; c <= cols - block_cols; ++c) {
            int idx = 0;
            for (int br = 0; br < block_rows; ++br) {
                for (int bc = 0; bc < block_cols; ++bc) {
                    block[idx++] = matrix[r + br][c + bc];
                }
            }

            const uint32_t subset_limit = (uint32_t)1u << (uint32_t)block_size;
            const size_t vl = __riscv_vsetvlmax_e32m1();
            const vuint32m1_t vid = __riscv_vid_v_u32m1(vl);

            vuint32m1_t vcount = __riscv_vmv_v_x_u32m1(0, vl);
            for (uint32_t mask_base = 1; mask_base < subset_limit; mask_base += (uint32_t)vl) {
                const uint32_t remaining = subset_limit - mask_base;
                const vbool32_t m_active = __riscv_vmsltu_vx_u32m1_b32(vid, remaining, vl);

                vuint32m1_t vmasks = __riscv_vadd_vx_u32m1(vid, mask_base, vl);
                vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vl);
                for (int k = 0; k < block_size; ++k) {
                    vuint32m1_t vbits_u = __riscv_vand_vx_u32m1(__riscv_vsrl_vx_u32m1(vmasks, (uint32_t)k, vl), 1u, vl);
                    vint32m1_t vbits = __riscv_vreinterpret_v_u32m1_i32m1(vbits_u);
                    vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vmul_vx_i32m1(vbits, block[k], vl), vl);
                }

                const vbool32_t m_match = __riscv_vmseq_vx_i32m1_b32(vsum, target_sum, vl);
                const vbool32_t m_inc = __riscv_vmand_mm_b32(m_active, m_match, vl);
                vcount = __riscv_vadd_vx_u32m1_m(m_inc, vcount, 1u, vl);
            }

            vuint32m1_t vzero = __riscv_vmv_v_x_u32m1(0, vl);
            vuint32m1_t vreduced = __riscv_vredsum_vs_u32m1_u32m1(vcount, vzero, vl);
            match_count += (unsigned long long)__riscv_vmv_x_s_u32m1_u32(vreduced);
        }
    }

    return match_count;
}
