/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1748
 * Dataset record id: teacher::codenet_3e9bedf15a7840d1_variant_b::grounded_direct_v1
 * sample_id: codenet_3e9bedf15a7840d1_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
 * profile_bucket: mat2d_fp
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
int reorder_blocks_by_vertical_sum(float *matrix, int rows, int cols, int block_cols) {
    if (matrix == 0 || rows <= 0 || cols <= 0 || block_cols <= 0) {
        return -1;
    }

    if (block_cols > cols) {
        block_cols = cols;
    }

    for (int r = 0; r < rows; ++r) {
        int up = (r > 0) ? (r - 1) : r;
        int down = (r + 1 < rows) ? (r + 1) : r;

        for (int block_start = 0; block_start < cols; block_start += block_cols) {
            int block_end = block_start + block_cols;
            if (block_end > cols) {
                block_end = cols;
            }

            for (int i = block_start; i < block_end - 1; ++i) {
                int best_col = i;
                float best_score =
                    matrix[up * cols + i] +
                    matrix[r * cols + i] +
                    matrix[down * cols + i];

                for (int j = i + 1; j < block_end; ++j) {
                    float score =
                        matrix[up * cols + j] +
                        matrix[r * cols + j] +
                        matrix[down * cols + j];

                    if (score < best_score) {
                        best_score = score;
                        best_col = j;
                    }
                }

                if (best_col != i) {
                    float tmp = matrix[r * cols + i];
                    matrix[r * cols + i] = matrix[r * cols + best_col];
                    matrix[r * cols + best_col] = tmp;
                }
            }
        }
    }

    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reorder_blocks_by_vertical_sum(float *matrix, int rows, int cols, int block_cols)
{
    if (matrix == 0 || rows <= 0 || cols <= 0 || block_cols <= 0) {
        return -1;
    }

    if (block_cols > cols) {
        block_cols = cols;
    }

    for (int r = 0; r < rows; ++r) {
        int up = (r > 0) ? (r - 1) : r;
        int down = (r + 1 < rows) ? (r + 1) : r;

        float *row_up = matrix + up * cols;
        float *row_mid = matrix + r * cols;
        float *row_down = matrix + down * cols;

        for (int block_start = 0; block_start < cols; block_start += block_cols) {
            int block_end = block_start + block_cols;
            if (block_end > cols) {
                block_end = cols;
            }

            for (int i = block_start; i < block_end - 1; ++i) {
                float best_score0 = row_up[i] + row_mid[i] + row_down[i];
                if (!(best_score0 == best_score0)) {
                    continue;
                }

                int len = block_end - i;
                size_t vlmax = __riscv_vsetvl_e32m1((size_t)len);
                vuint64m2_t vbest = __riscv_vmv_v_x_u64m2(UINT64_MAX, vlmax);

                int j = i;
                while (j < block_end) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(block_end - j));

                    vfloat32m1_t vup = __riscv_vle32_v_f32m1(row_up + j, vl);
                    vfloat32m1_t vmid = __riscv_vle32_v_f32m1(row_mid + j, vl);
                    vfloat32m1_t vdown = __riscv_vle32_v_f32m1(row_down + j, vl);
                    vfloat32m1_t vscore = __riscv_vfadd_vv_f32m1(vup, vmid, vl);
                    vscore = __riscv_vfadd_vv_f32m1(vscore, vdown, vl);

                    vuint32m1_t bits = __riscv_vreinterpret_v_f32m1_u32m1(vscore);
                    vuint32m1_t absbits = __riscv_vand_vx_u32m1(bits, 0x7FFFFFFFu, vl);
                    vbool32_t mzero = __riscv_vmseq_vx_u32m1_b32(absbits, 0, vl);
                    bits = __riscv_vmerge_vvm_u32m1(bits, absbits, mzero, vl);

                    vbool32_t mnan = __riscv_vmfne_vv_f32m1_b32(vscore, vscore, vl);
                    vuint32m1_t signbit = __riscv_vand_vx_u32m1(bits, 0x80000000u, vl);
                    vbool32_t mneg = __riscv_vmsne_vx_u32m1_b32(signbit, 0, vl);

                    vuint32m1_t ord_pos = __riscv_vxor_vx_u32m1(bits, 0x80000000u, vl);
                    vuint32m1_t ord_neg = __riscv_vnot_v_u32m1(bits, vl);
                    vuint32m1_t ord = __riscv_vmerge_vvm_u32m1(ord_pos, ord_neg, mneg, vl);

                    vuint32m1_t ord_nan = __riscv_vmv_v_x_u32m1(0xFFFFFFFFu, vl);
                    ord = __riscv_vmerge_vvm_u32m1(ord, ord_nan, mnan, vl);

                    vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
                    vid = __riscv_vadd_vx_u32m1(vid, (uint32_t)j, vl);

                    vuint64m2_t ord64 = __riscv_vzext_vf2_u64m2(ord, vl);
                    vuint64m2_t idx64 = __riscv_vzext_vf2_u64m2(vid, vl);
                    vuint64m2_t key = __riscv_vor_vv_u64m2(__riscv_vsll_vx_u64m2(ord64, 32, vl), idx64, vl);
                    vbest = __riscv_vminu_vv_u64m2(vbest, key, vl);

                    j += (int)vl;
                }

                vuint64m1_t vinit = __riscv_vmv_v_x_u64m1(UINT64_MAX, (size_t)1);
                vuint64m1_t vred = __riscv_vredminu_vs_u64m2_u64m1(vbest, vinit, vlmax);
                uint64_t best_key = 0;
                __riscv_vse64_v_u64m1(&best_key, vred, (size_t)1);

                int best_col = (int)(uint32_t)best_key;
                if (best_col != i) {
                    float tmp = row_mid[i];
                    row_mid[i] = row_mid[best_col];
                    row_mid[best_col] = tmp;
                }
            }
        }
    }

    return 0;
}
