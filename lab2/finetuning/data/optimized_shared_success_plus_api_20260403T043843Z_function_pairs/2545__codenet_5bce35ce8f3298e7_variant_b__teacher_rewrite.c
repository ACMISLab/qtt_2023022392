/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2545
 * Dataset record id: teacher::codenet_5bce35ce8f3298e7_variant_b::grounded_direct_v1
 * sample_id: codenet_5bce35ce8f3298e7_variant_b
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
void neighborhood_increasing_triplet_score(int rows, int cols, const int mat[rows][cols], int out[rows][cols]) {
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            out[r][c] = 0;
        }
    }

    for (int r = 1; r < rows - 1; ++r) {
        for (int c = 1; c < cols - 1; ++c) {
            int vals[9];
            int idx = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                for (int dc = -1; dc <= 1; ++dc) {
                    vals[idx++] = mat[r + dr][c + dc];
                }
            }

            int best_sum = 0;
            for (int i = 0; i <= 6; ++i) {
                for (int j = i + 1; j <= 7; ++j) {
                    if (vals[j] <= vals[i]) {
                        continue;
                    }
                    for (int k = j + 1; k <= 8; ++k) {
                        if (vals[k] <= vals[j]) {
                            continue;
                        }
                        int sum = vals[i] + vals[j] + vals[k];
                        if (sum > best_sum) {
                            best_sum = sum;
                        }
                    }
                }
            }

            out[r][c] = best_sum;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void neighborhood_increasing_triplet_score(int rows, int cols, const int mat[rows][cols], int out[rows][cols])
{
    for (int r = 0; r < rows; ++r) {
        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1((int32_t *)&out[r][c], vz, vl);
            c += (int)vl;
        }
    }

    if (rows < 3 || cols < 3) {
        return;
    }

    for (int r = 1; r < rows - 1; ++r) {
        int c = 1;
        while (c < cols - 1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));

            vint32m1_t v0 = __riscv_vle32_v_i32m1((const int32_t *)&mat[r - 1][c - 1], vl);
            vint32m1_t v1 = __riscv_vle32_v_i32m1((const int32_t *)&mat[r - 1][c], vl);
            vint32m1_t v2 = __riscv_vle32_v_i32m1((const int32_t *)&mat[r - 1][c + 1], vl);
            vint32m1_t v3 = __riscv_vle32_v_i32m1((const int32_t *)&mat[r][c - 1], vl);
            vint32m1_t v4 = __riscv_vle32_v_i32m1((const int32_t *)&mat[r][c], vl);
            vint32m1_t v5 = __riscv_vle32_v_i32m1((const int32_t *)&mat[r][c + 1], vl);
            vint32m1_t v6 = __riscv_vle32_v_i32m1((const int32_t *)&mat[r + 1][c - 1], vl);
            vint32m1_t v7 = __riscv_vle32_v_i32m1((const int32_t *)&mat[r + 1][c], vl);
            vint32m1_t v8 = __riscv_vle32_v_i32m1((const int32_t *)&mat[r + 1][c + 1], vl);

            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t vbest = vzero;

            vbool32_t mij;
            vint32m1_t vsum_ij;
            vbool32_t m;
            vint32m1_t vsum;

            mij = __riscv_vmsgt_vv_i32m1_b32(v1, v0, vl);
            vsum_ij = __riscv_vadd_vv_i32m1(v0, v1, vl);
            m = __riscv_vmand_mm_b32(mij, __riscv_vmsgt_vv_i32m1_b32(v2, v1, vl), vl);
            vsum = __riscv_vadd_vv_i32m1(vsum_ij, v2, vl);
            vbest = __riscv_vmax_vv_i32m1(vbest, __riscv_vmerge_vvm_i32m1(vzero, vsum, m, vl), vl);
            m = __riscv_vmand_mm_b32(mij, __riscv_vmsgt_vv_i32m1_b32(v3, v1, vl), vl);
            vsum = __riscv_vadd_vv_i32m1(vsum_ij, v3, vl);
            vbest = __riscv_vmax_vv_i32m1(vbest, __riscv_vmerge_vvm_i32m1(vzero, vsum, m, vl), vl);
            m = __riscv_vmand_mm_b32(mij, __riscv_vmsgt_vv_i32m1_b32(v4, v1, vl), vl);
            vsum = __riscv_vadd_vv_i32m1(vsum_ij, v4, vl);
            vbest = __riscv_vmax_vv_i32m1(vbest, __riscv_vmerge_vvm_i32m1(vzero, vsum, m, vl), vl);
            m = __riscv_vmand_mm_b32(mij, __riscv_vmsgt_vv_i32m1_b32(v5, v1, vl), vl);
            vsum = __riscv_vadd_vv_i32m1(vsum_ij, v5, vl);
            vbest = __riscv_vmax_vv_i32m1(vbest, __riscv_vmerge_vvm_i32m1(vzero, vsum, m, vl), vl);
            m = __riscv_vmand_mm_b32(mij, __riscv_vmsgt_vv_i32m1_b32(v6, v1, vl), vl);
            vsum = __riscv_vadd_vv_i32m1(vsum_ij, v6, vl);
            vbest = __riscv_vmax_vv_i32m1(vbest, __riscv_vmerge_vvm_i32m1(vzero, vsum, m, vl), vl);
            m = __riscv_vmand_mm_b32(mij, __riscv_vmsgt_vv_i32m1_b32(v7, v1, vl), vl);
            vsum = __riscv_vadd_vv_i32m1(vsum_ij, v7, vl);
            vbest = __riscv_vmax_vv_i32m1(vbest, __riscv_vmerge_vvm_i32m1(vzero, vsum, m, vl), vl);
            m = __riscv_vmand_mm_b32(mij, __riscv_vmsgt_vv_i32m1_b32(v8, v1, vl), vl);
            vsum = __riscv_vadd_vv_i32m1(vsum_ij, v8, vl);
            vbest = __riscv_vmax_vv_i32m1(vbest, __riscv_vmerge_vvm_i32m1(vzero, vsum, m, vl), vl);

            mij = __riscv_vmsgt_vv_i32m1_b32(v2, v0, vl);
            vsum_ij = __riscv_vadd_vv_i32m1(v0, v2, vl);
            m = __riscv_vmand_mm_b32(mij, __riscv_vmsgt_vv_i32m1_b32(v3, v2, vl), vl);
            vsum = __riscv_vadd_vv_i32m1(vsum_ij, v3, vl);
            vbest = __riscv_vmax_vv_i32m1(vbest, __riscv_vmerge_vvm_i32m1(vzero, vsum, m, vl), vl);
            m = __riscv_vmand_mm_b32(mij, __riscv_vmsgt_vv_i32m1_b32(v4, v2, vl), vl);
            vsum = __riscv_vadd_vv_i32m1(vsum_ij, v4, vl);
            vbest = __riscv_vmax_vv_i32m1(vbest, __riscv_vmerge_vvm_i32m1(vzero, vsum, m, vl), vl);
            m = __riscv_vmand_mm_b32(mij, __riscv_vmsgt_vv_i32m1_b32(v5, v2, vl), vl);
            vsum = __riscv_vadd_vv_i32m1(vsum_ij, v5, vl);
            vbest = __riscv_vmax_vv_i32m1(vbest, __riscv_vmerge_vvm_i32m1(vzero, vsum, m, vl), vl);
            m = __riscv_vmand_mm_b32(mij, __riscv_vmsgt_vv_i32m1_b32(v6, v2, vl), vl);
            vsum = __riscv_vadd_vv_i32m1(vsum_ij, v6, vl);
            vbest = __riscv_vmax_vv_i32m1(vbest, __riscv_vmerge_vvm_i32m1(vzero, vsum, m, vl), vl);
            m = __riscv_vmand_mm_b32(mij, __riscv_vmsgt_vv_i32m1_b32(v7, v2, vl), vl);
            vsum = __riscv_vadd_vv_i32m1(vsum_ij, v7, vl);
            vbest = __riscv_vmax_vv_i32m1(vbest, __riscv_vmerge_vvm_i32m1(vzero, vsum, m, vl), vl);
            m = __riscv_vmand_mm_b32(mij, __riscv_vmsgt_vv_i32m1_b32(v8, v2, vl), vl);
            vsum = __riscv_vadd_vv_i32m1(vsum_ij, v8, vl);
            vbest = __riscv_vmax_vv_i32m1(vbest, __riscv_vmerge_vvm_i32m1(vzero, vsum, m, vl), vl);

            mij = __riscv_vmsgt_vv_i32m1_b32(v3, v0, vl);
            vsum_ij = __riscv_vadd_vv_i32m1(v0, v3, vl);
            m = __riscv_vmand_mm_b32(mij, __riscv_vmsgt_vv_i32m1_b32(v4, v3, vl), vl);
            vsum = __riscv_vadd_vv_i32m1(vsum_ij, v4, vl);
            vbest = __riscv_vmax_vv_i32m1(vbest, __riscv_vmerge_vvm_i32m1(vzero, vsum, m, vl), vl);
            m = __riscv_vmand_mm_b32(mij, __riscv_vmsgt_vv_i32m1_b32(v5, v3, vl), vl);
            vsum = __riscv_vadd_vv_i32m1(vsum_ij, v5, vl);
            vbest = __riscv_vmax_vv_i32m1(vbest, __riscv_vmerge_vvm_i32m1(vzero, vsum, m, vl), vl);
            m = __riscv_vmand_mm_b32(mij, __riscv_vmsgt_vv_i32m1_b32(v6, v3, vl), vl);
            vsum = __riscv_vadd_vv_i32m1(vsum_ij, v6, vl);
            vbest = __riscv_vmax_vv_i32m1(vbest, __riscv_vmerge_vvm_i32m1(vzero, vsum, m, vl), vl);
            m = __riscv_vmand_mm_b32(mij, __riscv_vmsgt_vv_i32m1_b32(v7, v3, vl), vl);
            vsum = __riscv_vadd_vv_i32m1(vsum_ij, v7, vl);
            vbest = __riscv_vmax_vv_i32m1(vbest, __riscv_vmerge_vvm_i32m1(vzero, vsum, m, vl), vl);
            m = __riscv_vmand_mm_b32(mij, __riscv_vmsgt_vv_i32m1_b32(v8, v3, vl), vl);
            vsum = __riscv_vadd_vv_i32m1(vsum_ij, v8, vl);
            vbest = __riscv_vmax_vv_i32m1(vbest, __riscv_vmerge_vvm_i32m1(vzero, vsum, m, vl), vl);

            mij = __riscv_vmsgt_vv_i32m1_b32(v4, v0, vl);
            vsum_ij = __riscv_vadd_vv_i32m1(v0, v4, vl);
            m = __riscv_vmand_mm_b32(mij, __riscv_vmsgt_vv_i32m1_b32(v5, v4, vl), vl);
            vsum = __riscv_vadd_vv_i32m1(vsum_ij, v5, vl);
            vbest = __riscv_vmax_vv_i32m1(vbest, __riscv_vmerge_vvm_i32m1(vzero, vsum, m, vl), vl);
            m = __riscv_vmand_mm_b32(mij, __riscv_vmsgt_vv_i32m1_b32(v6, v4, vl), vl);
            vsum = __riscv_vadd_vv_i32m1(vsum_ij, v6, vl);
            vbest = __riscv_vmax_vv_i32m1(vbest, __riscv_vmerge_vvm_i32m1(vzero, vsum, m, vl), vl);
            m = __riscv_vmand_mm_b32(mij, __riscv_vmsgt_vv_i32m1_b32(v7, v4, vl), vl);
            vsum = __riscv_vadd_vv_i32m1(vsum_ij, v7, vl);
            vbest = __riscv_vmax_vv_i32m1(vbest, __riscv_vmerge_vvm_i32m1(vzero, vsum, m, vl), vl);
            m = __riscv_vmand_mm_b32(mij, __riscv_vmsgt_vv_i32m1_b32(v8, v4, vl), vl);
            vsum = __riscv_vadd_vv_i32m1(vsum_ij, v8, vl);
            vbest = __riscv_vmax_vv_i32m1(vbest, __riscv_vmerge_vvm_i32m1(vzero, vsum, m, vl), vl);

            mij = __riscv_vmsgt_vv_i32m1_b32(v5, v0, vl);
            vsum_ij = __riscv_vadd_vv_i32m1(v0, v5, vl);
            m = __riscv_vmand_mm_b32(mij, __riscv_vmsgt_vv_i32m1_b32(v6, v5, vl), vl);
            vsum = __riscv_vadd_vv_i32m1(vsum_ij, v6, vl);
            vbest = __riscv_vmax_vv_i32m1(vbest, __riscv_vmerge_vvm_i32m1(vzero, vsum, m, vl), vl);
            m = __riscv_vmand_mm_b32(mij, __riscv_vmsgt_vv_i32m1_b32(v7, v5, vl), vl);
            vsum = __riscv_vadd_vv_i32m1(vsum_ij, v7, vl);
            vbest = __riscv_vmax_vv_i32m1(vbest, __riscv_vmerge_vvm_i32m1(vzero, vsum, m, vl), vl);
            m = __riscv_vmand_mm_b32(mij, __riscv_vmsgt_vv_i32m1_b32(v8, v5, vl), vl);
            vsum = __riscv_vadd_vv_i32m1(vsum_ij, v8, vl);
            vbest = __riscv_vmax_vv_i32m1(vbest, __riscv_vmerge_vvm_i32m1(vzero, vsum, m, vl), vl);

            mij = __riscv_vmsgt_vv_i32m1_b32(v6, v0, vl);
            vsum_ij = __riscv_vadd_vv_i32m1(v0, v6, vl);
            m = __riscv_vmand_mm_b32(mij, __riscv_vmsgt_vv_i32m1_b32(v7, v6, vl), vl);
            vsum = __riscv_vadd_vv_i32m1(vsum_ij, v7, vl);
            vbest = __riscv_vmax_vv_i32m1(vbest, __riscv_vmerge_vvm_i32m1(vzero, vsum, m, vl), vl);
            m = __riscv_vmand_mm_b32(mij, __riscv_vmsgt_vv_i32m1_b32(v8, v6, vl), vl);
            vsum = __riscv_vadd_vv_i32m1(vsum_ij, v8, vl);
            vbest = __riscv_vmax_vv_i32m1(vbest, __riscv_vmerge_vvm_i32m1(vzero, vsum, m, vl), vl);

            mij = __riscv_vmsgt_vv_i32m1_b32(v7, v0, vl);
            vsum_ij = __riscv_vadd_vv_i32m1(v0, v7, vl);
            m = __riscv_vmand_mm_b32(mij, __riscv_vmsgt_vv_i32m1_b32(v8, v7, vl), vl);
            vsum = __riscv_vadd_vv_i32m1(vsum_ij, v8, vl);
            vbest = __riscv_vmax_vv_i32m1(vbest, __riscv_vmerge_vvm_i32m1(vzero, vsum, m, vl), vl);

            mij = __riscv_vmsgt_vv_i32m1_b32(v2, v1, vl);
            vsum_ij = __riscv_vadd_vv_i32m1(v1, v2, vl);
            m = __riscv_vmand_mm_b32(mij, __riscv_vmsgt_vv_i32m1_b32(v3, v2, vl), vl);
            vsum = __riscv_vadd_vv_i32m1(vsum_ij, v3, vl);
            vbest = __riscv_vmax_vv_i32m1(vbest, __riscv_vmerge_vvm_i32m1(vzero, vsum, m, vl), vl);
            m = __riscv_vmand_mm_b32(mij, __riscv_vmsgt_vv_i32m1_b32(v4, v2, vl), vl);
            vsum = __riscv_vadd_vv_i32m1(vsum_ij, v4, vl);
            vbest = __riscv_vmax_vv_i32m1(vbest, __riscv_vmerge_vvm_i32m1(vzero, vsum, m, vl), vl);
            m = __riscv_vmand_mm_b32(mij, __riscv_vmsgt_vv_i32m1_b32(v5, v2, vl), vl);
            vsum = __riscv_vadd_vv_i32m1(vsum_ij, v5, vl);
            vbest = __riscv_vmax_vv_i32m1(vbest, __riscv_vmerge_vvm_i32m1(vzero, vsum, m, vl), vl);
            m = __riscv_vmand_mm_b32(mij, __riscv_vmsgt_vv_i32m1_b32(v6, v2, vl), vl);
            vsum = __riscv_vadd_vv_i32m1(vsum_ij, v6, vl);
            vbest = __riscv_vmax_vv_i32m1(vbest, __riscv_vmerge_vvm_i32m1(vzero, vsum, m, vl), vl);
            m = __riscv_vmand_mm_b32(mij, __riscv_vmsgt_vv_i32m1_b32(v7, v2, vl), vl);
            vsum = __riscv_vadd_vv_i32m1(vsum_ij, v7, vl);
            vbest = __riscv_vmax_vv_i32m1(vbest, __riscv_vmerge_vvm_i32m1(vzero, vsum, m, vl), vl);
            m = __riscv_vmand_mm_b32(mij, __riscv_vmsgt_vv_i32m1_b32(v8, v2, vl), vl);
            vsum = __riscv_vadd_vv_i32m1(vsum_ij, v8, vl);
            vbest = __riscv_vmax_vv_i32m1(vbest, __riscv_vmerge_vvm_i32m1(vzero, vsum, m, vl), vl);

            mij = __riscv_vmsgt_vv_i32m1_b32(v3, v1, vl);
            vsum_ij = __riscv_vadd_vv_i32m1(v1, v3, vl);
            m = __riscv_vmand_mm_b32(mij, __riscv_vmsgt_vv_i32m1_b32(v4, v3, vl), vl);
            vsum = __riscv_vadd_vv_i32m1(vsum_ij, v4, vl);
            vbest = __riscv_vmax_vv_i32m1(vbest, __riscv_vmerge_vvm_i32m1(vzero, vsum, m, vl), vl);
            m = __riscv_vmand_mm_b32(mij, __riscv_vmsgt_vv_i32m1_b32(v5, v3, vl), vl);
            vsum = __riscv_vadd_vv_i32m1(vsum_ij, v5, vl);
            vbest = __riscv_vmax_vv_i32m1(vbest, __riscv_vmerge_vvm_i32m1(vzero, vsum, m, vl), vl);
            m = __riscv_vmand_mm_b32(mij, __riscv_vmsgt_vv_i32m1_b32(v6, v3, vl), vl);
            vsum = __riscv_vadd_vv_i32m1(vsum_ij, v6, vl);
            vbest = __riscv_vmax_vv_i32m1(vbest, __riscv_vmerge_vvm_i32m1(vzero, vsum, m, vl), vl);
            m = __riscv_vmand_mm_b32(mij, __riscv_vmsgt_vv_i32m1_b32(v7, v3, vl), vl);
            vsum = __riscv_vadd_vv_i32m1(vsum_ij, v7, vl);
            vbest = __riscv_vmax_vv_i32m1(vbest, __riscv_vmerge_vvm_i32m1(vzero, vsum, m, vl), vl);
            m = __riscv_vmand_mm_b32(mij, __riscv_vmsgt_vv_i32m1_b32(v8, v3, vl), vl);
            vsum = __riscv_vadd_vv_i32m1(vsum_ij, v8, vl);
            vbest = __riscv_vmax_vv_i32m1(vbest, __riscv_vmerge_vvm_i32m1(vzero, vsum, m, vl), vl);

            mij = __riscv_vmsgt_vv_i32m1_b32(v4, v1, vl);
            vsum_ij = __riscv_vadd_vv_i32m1(v1, v4, vl);
            m = __riscv_vmand_mm_b32(mij, __riscv_vmsgt_vv_i32m1_b32(v5, v4, vl), vl);
            vsum = __riscv_vadd_vv_i32m1(vsum_ij, v5, vl);
            vbest = __riscv_vmax_vv_i32m1(vbest, __riscv_vmerge_vvm_i32m1(vzero, vsum, m, vl), vl);
            m = __riscv_vmand_mm_b32(mij, __riscv_vmsgt_vv_i32m1_b32(v6, v4, vl), vl);
            vsum = __riscv_vadd_vv_i32m1(vsum_ij, v6, vl);
            vbest = __riscv_vmax_vv_i32m1(vbest, __riscv_vmerge_vvm_i32m1(vzero, vsum, m, vl), vl);
            m = __riscv_vmand_mm_b32(mij, __riscv_vmsgt_vv_i32m1_b32(v7, v4, vl), vl);
            vsum = __riscv_vadd_vv_i32m1(vsum_ij, v7, vl);
            vbest = __riscv_vmax_vv_i32m1(vbest, __riscv_vmerge_vvm_i32m1(vzero, vsum, m, vl), vl);
            m = __riscv_vmand_mm_b32(mij, __riscv_vmsgt_vv_i32m1_b32(v8, v4, vl), vl);
            vsum = __riscv_vadd_vv_i32m1(vsum_ij, v8, vl);
            vbest = __riscv_vmax_vv_i32m1(vbest, __riscv_vmerge_vvm_i32m1(vzero, vsum, m, vl), vl);

            mij = __riscv_vmsgt_vv_i32m1_b32(v5, v1, vl);
            vsum_ij = __riscv_vadd_vv_i32m1(v1, v5, vl);
            m = __riscv_vmand_mm_b32(mij, __riscv_vmsgt_vv_i32m1_b32(v6, v5, vl), vl);
            vsum = __riscv_vadd_vv_i32m1(vsum_ij, v6, vl);
            vbest = __riscv_vmax_vv_i32m1(vbest, __riscv_vmerge_vvm_i32m1(vzero, vsum, m, vl), vl);
            m = __riscv_vmand_mm_b32(mij, __riscv_vmsgt_vv_i32m1_b32(v7, v5, vl), vl);
            vsum = __riscv_vadd_vv_i32m1(vsum_ij, v7, vl);
            vbest = __riscv_vmax_vv_i32m1(vbest, __riscv_vmerge_vvm_i32m1(vzero, vsum, m, vl), vl);
            m = __riscv_vmand_mm_b32(mij, __riscv_vmsgt_vv_i32m1_b32(v8, v5, vl), vl);
            vsum = __riscv_vadd_vv_i32m1(vsum_ij, v8, vl);
            vbest = __riscv_vmax_vv_i32m1(vbest, __riscv_vmerge_vvm_i32m1(vzero, vsum, m, vl), vl);

            mij = __riscv_vmsgt_vv_i32m1_b32(v6, v1, vl);
            vsum_ij = __riscv_vadd_vv_i32m1(v1, v6, vl);
            m = __riscv_vmand_mm_b32(mij, __riscv_vmsgt_vv_i32m1_b32(v7, v6, vl), vl);
            vsum = __riscv_vadd_vv_i32m1(vsum_ij, v7, vl);
            vbest = __riscv_vmax_vv_i32m1(vbest, __riscv_vmerge_vvm_i32m1(vzero, vsum, m, vl), vl);
            m = __riscv_vmand_mm_b32(mij, __riscv_vmsgt_vv_i32m1_b32(v8, v6, vl), vl);
            vsum = __riscv_vadd_vv_i32m1(vsum_ij, v8, vl);
            vbest = __riscv_vmax_vv_i32m1(vbest, __riscv_vmerge_vvm_i32m1(vzero, vsum, m, vl), vl);

            mij = __riscv_vmsgt_vv_i32m1_b32(v7, v1, vl);
            vsum_ij = __riscv_vadd_vv_i32m1(v1, v7, vl);
            m = __riscv_vmand_mm_b32(mij, __riscv_vmsgt_vv_i32m1_b32(v8, v7, vl), vl);
            vsum = __riscv_vadd_vv_i32m1(vsum_ij, v8, vl);
            vbest = __riscv_vmax_vv_i32m1(vbest, __riscv_vmerge_vvm_i32m1(vzero, vsum, m, vl), vl);

            mij = __riscv_vmsgt_vv_i32m1_b32(v3, v2, vl);
            vsum_ij = __riscv_vadd_vv_i32m1(v2, v3, vl);
            m = __riscv_vmand_mm_b32(mij, __riscv_vmsgt_vv_i32m1_b32(v4, v3, vl), vl);
            vsum = __riscv_vadd_vv_i32m1(vsum_ij, v4, vl);
            vbest = __riscv_vmax_vv_i32m1(vbest, __riscv_vmerge_vvm_i32m1(vzero, vsum, m, vl), vl);
            m = __riscv_vmand_mm_b32(mij, __riscv_vmsgt_vv_i32m1_b32(v5, v3, vl), vl);
            vsum = __riscv_vadd_vv_i32m1(vsum_ij, v5, vl);
            vbest = __riscv_vmax_vv_i32m1(vbest, __riscv_vmerge_vvm_i32m1(vzero, vsum, m, vl), vl);
            m = __riscv_vmand_mm_b32(mij, __riscv_vmsgt_vv_i32m1_b32(v6, v3, vl), vl);
            vsum = __riscv_vadd_vv_i32m1(vsum_ij, v6, vl);
            vbest = __riscv_vmax_vv_i32m1(vbest, __riscv_vmerge_vvm_i32m1(vzero, vsum, m, vl), vl);
            m = __riscv_vmand_mm_b32(mij, __riscv_vmsgt_vv_i32m1_b32(v7, v3, vl), vl);
            vsum = __riscv_vadd_vv_i32m1(vsum_ij, v7, vl);
            vbest = __riscv_vmax_vv_i32m1(vbest, __riscv_vmerge_vvm_i32m1(vzero, vsum, m, vl), vl);
            m = __riscv_vmand_mm_b32(mij, __riscv_vmsgt_vv_i32m1_b32(v8, v3, vl), vl);
            vsum = __riscv_vadd_vv_i32m1(vsum_ij, v8, vl);
            vbest = __riscv_vmax_vv_i32m1(vbest, __riscv_vmerge_vvm_i32m1(vzero, vsum, m, vl), vl);

            mij = __riscv_vmsgt_vv_i32m1_b32(v4, v2, vl);
            vsum_ij = __riscv_vadd_vv_i32m1(v2, v4, vl);
            m = __riscv_vmand_mm_b32(mij, __riscv_vmsgt_vv_i32m1_b32(v5, v4, vl), vl);
            vsum = __riscv_vadd_vv_i32m1(vsum_ij, v5, vl);
            vbest = __riscv_vmax_vv_i32m1(vbest, __riscv_vmerge_vvm_i32m1(vzero, vsum, m, vl), vl);
            m = __riscv_vmand_mm_b32(mij, __riscv_vmsgt_vv_i32m1_b32(v6, v4, vl), vl);
            vsum = __riscv_vadd_vv_i32m1(vsum_ij, v6, vl);
            vbest = __riscv_vmax_vv_i32m1(vbest, __riscv_vmerge_vvm_i32m1(vzero, vsum, m, vl), vl);
            m = __riscv_vmand_mm_b32(mij, __riscv_vmsgt_vv_i32m1_b32(v7, v4, vl), vl);
            vsum = __riscv_vadd_vv_i32m1(vsum_ij, v7, vl);
            vbest = __riscv_vmax_vv_i32m1(vbest, __riscv_vmerge_vvm_i32m1(vzero, vsum, m, vl), vl);
            m = __riscv_vmand_mm_b32(mij, __riscv_vmsgt_vv_i32m1_b32(v8, v4, vl), vl);
            vsum = __riscv_vadd_vv_i32m1(vsum_ij, v8, vl);
            vbest = __riscv_vmax_vv_i32m1(vbest, __riscv_vmerge_vvm_i32m1(vzero, vsum, m, vl), vl);

            mij = __riscv_vmsgt_vv_i32m1_b32(v5, v2, vl);
            vsum_ij = __riscv_vadd_vv_i32m1(v2, v5, vl);
            m = __riscv_vmand_mm_b32(mij, __riscv_vmsgt_vv_i32m1_b32(v6, v5, vl), vl);
            vsum = __riscv_vadd_vv_i32m1(vsum_ij, v6, vl);
            vbest = __riscv_vmax_vv_i32m1(vbest, __riscv_vmerge_vvm_i32m1(vzero, vsum, m, vl), vl);
            m = __riscv_vmand_mm_b32(mij, __riscv_vmsgt_vv_i32m1_b32(v7, v5, vl), vl);
            vsum = __riscv_vadd_vv_i32m1(vsum_ij, v7, vl);
            vbest = __riscv_vmax_vv_i32m1(vbest, __riscv_vmerge_vvm_i32m1(vzero, vsum, m, vl), vl);
            m = __riscv_vmand_mm_b32(mij, __riscv_vmsgt_vv_i32m1_b32(v8, v5, vl), vl);
            vsum = __riscv_vadd_vv_i32m1(vsum_ij, v8, vl);
            vbest = __riscv_vmax_vv_i32m1(vbest, __riscv_vmerge_vvm_i32m1(vzero, vsum, m, vl), vl);

            mij = __riscv_vmsgt_vv_i32m1_b32(v6, v2, vl);
            vsum_ij = __riscv_vadd_vv_i32m1(v2, v6, vl);
            m = __riscv_vmand_mm_b32(mij, __riscv_vmsgt_vv_i32m1_b32(v7, v6, vl), vl);
            vsum = __riscv_vadd_vv_i32m1(vsum_ij, v7, vl);
            vbest = __riscv_vmax_vv_i32m1(vbest, __riscv_vmerge_vvm_i32m1(vzero, vsum, m, vl), vl);
            m = __riscv_vmand_mm_b32(mij, __riscv_vmsgt_vv_i32m1_b32(v8, v6, vl), vl);
            vsum = __riscv_vadd_vv_i32m1(vsum_ij, v8, vl);
            vbest = __riscv_vmax_vv_i32m1(vbest, __riscv_vmerge_vvm_i32m1(vzero, vsum, m, vl), vl);

            mij = __riscv_vmsgt_vv_i32m1_b32(v7, v2, vl);
            vsum_ij = __riscv_vadd_vv_i32m1(v2, v7, vl);
            m = __riscv_vmand_mm_b32(mij, __riscv_vmsgt_vv_i32m1_b32(v8, v7, vl), vl);
            vsum = __riscv_vadd_vv_i32m1(vsum_ij, v8, vl);
            vbest = __riscv_vmax_vv_i32m1(vbest, __riscv_vmerge_vvm_i32m1(vzero, vsum, m, vl), vl);

            mij = __riscv_vmsgt_vv_i32m1_b32(v4, v3, vl);
            vsum_ij = __riscv_vadd_vv_i32m1(v3, v4, vl);
            m = __riscv_vmand_mm_b32(mij, __riscv_vmsgt_vv_i32m1_b32(v5, v4, vl), vl);
            vsum = __riscv_vadd_vv_i32m1(vsum_ij, v5, vl);
            vbest = __riscv_vmax_vv_i32m1(vbest, __riscv_vmerge_vvm_i32m1(vzero, vsum, m, vl), vl);
            m = __riscv_vmand_mm_b32(mij, __riscv_vmsgt_vv_i32m1_b32(v6, v4, vl), vl);
            vsum = __riscv_vadd_vv_i32m1(vsum_ij, v6, vl);
            vbest = __riscv_vmax_vv_i32m1(vbest, __riscv_vmerge_vvm_i32m1(vzero, vsum, m, vl), vl);
            m = __riscv_vmand_mm_b32(mij, __riscv_vmsgt_vv_i32m1_b32(v7, v4, vl), vl);
            vsum = __riscv_vadd_vv_i32m1(vsum_ij, v7, vl);
            vbest = __riscv_vmax_vv_i32m1(vbest, __riscv_vmerge_vvm_i32m1(vzero, vsum, m, vl), vl);
            m = __riscv_vmand_mm_b32(mij, __riscv_vmsgt_vv_i32m1_b32(v8, v4, vl), vl);
            vsum = __riscv_vadd_vv_i32m1(vsum_ij, v8, vl);
            vbest = __riscv_vmax_vv_i32m1(vbest, __riscv_vmerge_vvm_i32m1(vzero, vsum, m, vl), vl);

            mij = __riscv_vmsgt_vv_i32m1_b32(v5, v3, vl);
            vsum_ij = __riscv_vadd_vv_i32m1(v3, v5, vl);
            m = __riscv_vmand_mm_b32(mij, __riscv_vmsgt_vv_i32m1_b32(v6, v5, vl), vl);
            vsum = __riscv_vadd_vv_i32m1(vsum_ij, v6, vl);
            vbest = __riscv_vmax_vv_i32m1(vbest, __riscv_vmerge_vvm_i32m1(vzero, vsum, m, vl), vl);
            m = __riscv_vmand_mm_b32(mij, __riscv_vmsgt_vv_i32m1_b32(v7, v5, vl), vl);
            vsum = __riscv_vadd_vv_i32m1(vsum_ij, v7, vl);
            vbest = __riscv_vmax_vv_i32m1(vbest, __riscv_vmerge_vvm_i32m1(vzero, vsum, m, vl), vl);
            m = __riscv_vmand_mm_b32(mij, __riscv_vmsgt_vv_i32m1_b32(v8, v5, vl), vl);
            vsum = __riscv_vadd_vv_i32m1(vsum_ij, v8, vl);
            vbest = __riscv_vmax_vv_i32m1(vbest, __riscv_vmerge_vvm_i32m1(vzero, vsum, m, vl), vl);

            mij = __riscv_vmsgt_vv_i32m1_b32(v6, v3, vl);
            vsum_ij = __riscv_vadd_vv_i32m1(v3, v6, vl);
            m = __riscv_vmand_mm_b32(mij, __riscv_vmsgt_vv_i32m1_b32(v7, v6, vl), vl);
            vsum = __riscv_vadd_vv_i32m1(vsum_ij, v7, vl);
            vbest = __riscv_vmax_vv_i32m1(vbest, __riscv_vmerge_vvm_i32m1(vzero, vsum, m, vl), vl);
            m = __riscv_vmand_mm_b32(mij, __riscv_vmsgt_vv_i32m1_b32(v8, v6, vl), vl);
            vsum = __riscv_vadd_vv_i32m1(vsum_ij, v8, vl);
            vbest = __riscv_vmax_vv_i32m1(vbest, __riscv_vmerge_vvm_i32m1(vzero, vsum, m, vl), vl);

            mij = __riscv_vmsgt_vv_i32m1_b32(v7, v3, vl);
            vsum_ij = __riscv_vadd_vv_i32m1(v3, v7, vl);
            m = __riscv_vmand_mm_b32(mij, __riscv_vmsgt_vv_i32m1_b32(v8, v7, vl), vl);
            vsum = __riscv_vadd_vv_i32m1(vsum_ij, v8, vl);
            vbest = __riscv_vmax_vv_i32m1(vbest, __riscv_vmerge_vvm_i32m1(vzero, vsum, m, vl), vl);

            mij = __riscv_vmsgt_vv_i32m1_b32(v5, v4, vl);
            vsum_ij = __riscv_vadd_vv_i32m1(v4, v5, vl);
            m = __riscv_vmand_mm_b32(mij, __riscv_vmsgt_vv_i32m1_b32(v6, v5, vl), vl);
            vsum = __riscv_vadd_vv_i32m1(vsum_ij, v6, vl);
            vbest = __riscv_vmax_vv_i32m1(vbest, __riscv_vmerge_vvm_i32m1(vzero, vsum, m, vl), vl);
            m = __riscv_vmand_mm_b32(mij, __riscv_vmsgt_vv_i32m1_b32(v7, v5, vl), vl);
            vsum = __riscv_vadd_vv_i32m1(vsum_ij, v7, vl);
            vbest = __riscv_vmax_vv_i32m1(vbest, __riscv_vmerge_vvm_i32m1(vzero, vsum, m, vl), vl);
            m = __riscv_vmand_mm_b32(mij, __riscv_vmsgt_vv_i32m1_b32(v8, v5, vl), vl);
            vsum = __riscv_vadd_vv_i32m1(vsum_ij, v8, vl);
            vbest = __riscv_vmax_vv_i32m1(vbest, __riscv_vmerge_vvm_i32m1(vzero, vsum, m, vl), vl);

            mij = __riscv_vmsgt_vv_i32m1_b32(v6, v4, vl);
            vsum_ij = __riscv_vadd_vv_i32m1(v4, v6, vl);
            m = __riscv_vmand_mm_b32(mij, __riscv_vmsgt_vv_i32m1_b32(v7, v6, vl), vl);
            vsum = __riscv_vadd_vv_i32m1(vsum_ij, v7, vl);
            vbest = __riscv_vmax_vv_i32m1(vbest, __riscv_vmerge_vvm_i32m1(vzero, vsum, m, vl), vl);
            m = __riscv_vmand_mm_b32(mij, __riscv_vmsgt_vv_i32m1_b32(v8, v6, vl), vl);
            vsum = __riscv_vadd_vv_i32m1(vsum_ij, v8, vl);
            vbest = __riscv_vmax_vv_i32m1(vbest, __riscv_vmerge_vvm_i32m1(vzero, vsum, m, vl), vl);

            mij = __riscv_vmsgt_vv_i32m1_b32(v7, v4, vl);
            vsum_ij = __riscv_vadd_vv_i32m1(v4, v7, vl);
            m = __riscv_vmand_mm_b32(mij, __riscv_vmsgt_vv_i32m1_b32(v8, v7, vl), vl);
            vsum = __riscv_vadd_vv_i32m1(vsum_ij, v8, vl);
            vbest = __riscv_vmax_vv_i32m1(vbest, __riscv_vmerge_vvm_i32m1(vzero, vsum, m, vl), vl);

            mij = __riscv_vmsgt_vv_i32m1_b32(v6, v5, vl);
            vsum_ij = __riscv_vadd_vv_i32m1(v5, v6, vl);
            m = __riscv_vmand_mm_b32(mij, __riscv_vmsgt_vv_i32m1_b32(v7, v6, vl), vl);
            vsum = __riscv_vadd_vv_i32m1(vsum_ij, v7, vl);
            vbest = __riscv_vmax_vv_i32m1(vbest, __riscv_vmerge_vvm_i32m1(vzero, vsum, m, vl), vl);
            m = __riscv_vmand_mm_b32(mij, __riscv_vmsgt_vv_i32m1_b32(v8, v6, vl), vl);
            vsum = __riscv_vadd_vv_i32m1(vsum_ij, v8, vl);
            vbest = __riscv_vmax_vv_i32m1(vbest, __riscv_vmerge_vvm_i32m1(vzero, vsum, m, vl), vl);

            mij = __riscv_vmsgt_vv_i32m1_b32(v7, v5, vl);
            vsum_ij = __riscv_vadd_vv_i32m1(v5, v7, vl);
            m = __riscv_vmand_mm_b32(mij, __riscv_vmsgt_vv_i32m1_b32(v8, v7, vl), vl);
            vsum = __riscv_vadd_vv_i32m1(vsum_ij, v8, vl);
            vbest = __riscv_vmax_vv_i32m1(vbest, __riscv_vmerge_vvm_i32m1(vzero, vsum, m, vl), vl);

            mij = __riscv_vmsgt_vv_i32m1_b32(v7, v6, vl);
            vsum_ij = __riscv_vadd_vv_i32m1(v6, v7, vl);
            m = __riscv_vmand_mm_b32(mij, __riscv_vmsgt_vv_i32m1_b32(v8, v7, vl), vl);
            vsum = __riscv_vadd_vv_i32m1(vsum_ij, v8, vl);
            vbest = __riscv_vmax_vv_i32m1(vbest, __riscv_vmerge_vvm_i32m1(vzero, vsum, m, vl), vl);

            __riscv_vse32_v_i32m1((int32_t *)&out[r][c], vbest, vl);

            c += (int)vl;
        }
    }
}
