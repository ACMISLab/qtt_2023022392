/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5504
 * Dataset record id: teacher::codenet_dab796f44dd71b29_variant_b::grounded_direct_v1
 * sample_id: codenet_dab796f44dd71b29_variant_b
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
int check_masked_band_order(const int *mat, int rows, int cols, unsigned int row_mask)
{
    int prev_band_score = 0;
    int has_prev_band = 0;

    for (int r = 0; r + 1 < rows && r < 32; ++r) {
        if ((row_mask & (1u << r)) == 0u) {
            continue;
        }

        int prev_block = 0;
        int has_prev_block = 0;
        int band_score = 0;

        for (int c = 0; c + 1 < cols; ++c) {
            int block_sum =
                mat[r * cols + c] +
                mat[r * cols + c + 1] +
                mat[(r + 1) * cols + c] +
                mat[(r + 1) * cols + c + 1];

            if (has_prev_block && block_sum < prev_block) {
                return 0;
            }

            prev_block = block_sum;
            has_prev_block = 1;
            band_score += block_sum;
        }

        if (has_prev_band && band_score < prev_band_score) {
            return 0;
        }

        prev_band_score = band_score;
        has_prev_band = 1;
    }

    return 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int check_masked_band_order(const int *mat, int rows, int cols, unsigned int row_mask)
{
    int prev_band_score = 0;
    int has_prev_band = 0;

    for (int r = 0; r + 1 < rows && r < 32; ++r) {
        if ((row_mask & (1u << r)) == 0u) {
            continue;
        }

        int band_score = 0;
        if (cols > 1) {
            const int *row0 = mat + r * cols;
            const int *row1 = mat + (r + 1) * cols;
            int block_count = cols - 1;

            size_t vlmax = __riscv_vsetvl_e32m1((size_t)block_count);
            vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

            int prev_block = 0;
            int has_prev_block = 0;

            int c = 0;
            while (c < block_count) {
                int remaining = block_count - c;
                size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);

                vint32m1_t v00 = __riscv_vle32_v_i32m1((const int32_t *)(row0 + c), vl);
                vint32m1_t v01 = __riscv_vle32_v_i32m1((const int32_t *)(row0 + c + 1), vl);
                vint32m1_t v10 = __riscv_vle32_v_i32m1((const int32_t *)(row1 + c), vl);
                vint32m1_t v11 = __riscv_vle32_v_i32m1((const int32_t *)(row1 + c + 1), vl);

                vint32m1_t vsum = __riscv_vadd_vv_i32m1(v00, v01, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, v10, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, v11, vl);

                int first = __riscv_vmv_x_s_i32m1_i32(vsum);
                int prev0 = has_prev_block ? prev_block : first;
                vint32m1_t vprev = __riscv_vslide1up_vx_i32m1(vsum, prev0, vl);
                vbool32_t mdec = __riscv_vmslt_vv_i32m1_b32(vsum, vprev, vl);
                if (__riscv_vfirst_m_b32(mdec, vl) >= 0) {
                    return 0;
                }

                vint32m1_t vlast = __riscv_vslidedown_vx_i32m1(vsum, vl - 1, vl);
                prev_block = __riscv_vmv_x_s_i32m1_i32(vlast);
                has_prev_block = 1;

                vacc = __riscv_vadd_vv_i32m1(vacc, vsum, vl);
                c += (int)vl;
            }

            vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, __riscv_vmv_v_x_i32m1(0, vlmax), vlmax);
            band_score = __riscv_vmv_x_s_i32m1_i32(vred);
        }

        if (has_prev_band && band_score < prev_band_score) {
            return 0;
        }

        prev_band_score = band_score;
        has_prev_band = 1;
    }

    return 1;
}
