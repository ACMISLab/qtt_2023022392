/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1841
 * Dataset record id: teacher::codenet_4217d88d85e8caeb_variant_b::grounded_direct_v1
 * sample_id: codenet_4217d88d85e8caeb_variant_b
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
int count_weighted_2x2_blocks(const int *matrix, int rows, int cols, int k) {
    int num = 0;
    int r, c, dr, dc;

    if (matrix == 0 || rows < 2 || cols < 2) {
        return 0;
    }

    for (r = 0; r < rows - 1; ++r) {
        for (c = 0; c < cols - 1; ++c) {
            int block_sum = 0;
            for (dr = 0; dr < 2; ++dr) {
                for (dc = 0; dc < 2; ++dc) {
                    block_sum += matrix[(r + dr) * cols + (c + dc)];
                }
            }
            if (block_sum + r + c == k) {
                num++;
            }
        }
    }

    return num;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_weighted_2x2_blocks(const int *matrix, int rows, int cols, int k)
{
    int num = 0;

    if (matrix == 0 || rows < 2 || cols < 2) {
        return 0;
    }

    int limit = cols - 1;
    size_t vl = __riscv_vsetvl_e32m1((size_t)limit);
    int vec_w = (int)vl;
    if (vec_w <= 0) {
        vec_w = 1;
    }
    int c_vec_end = limit - (limit % vec_w);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
    vuint32m1_t vid_u = __riscv_vid_v_u32m1(vl);
    vint32m1_t vid = __riscv_vreinterpret_v_u32m1_i32m1(vid_u);

    for (int r = 0; r < rows - 1; ++r) {
        const int32_t *row0 = (const int32_t *)(matrix + r * cols);
        const int32_t *row1 = (const int32_t *)(matrix + (r + 1) * cols);
        vint32m1_t vcount = vzero;

        for (int c = 0; c < c_vec_end; c += vec_w) {
            vint32m1_t v00 = __riscv_vle32_v_i32m1(row0 + c, vl);
            vint32m1_t v01 = __riscv_vle32_v_i32m1(row0 + c + 1, vl);
            vint32m1_t v10 = __riscv_vle32_v_i32m1(row1 + c, vl);
            vint32m1_t v11 = __riscv_vle32_v_i32m1(row1 + c + 1, vl);

            vint32m1_t top = __riscv_vadd_vv_i32m1(v00, v01, vl);
            vint32m1_t bot = __riscv_vadd_vv_i32m1(v10, v11, vl);
            vint32m1_t sum = __riscv_vadd_vv_i32m1(top, bot, vl);

            vint32m1_t idx = __riscv_vadd_vx_i32m1(vid, c, vl);
            vint32m1_t weighted = __riscv_vadd_vv_i32m1(__riscv_vadd_vx_i32m1(sum, r, vl), idx, vl);
            vbool32_t match = __riscv_vmseq_vx_i32m1_b32(weighted, k, vl);
            vcount = __riscv_vadd_vx_i32m1_m(match, vcount, 1, vl);
        }

        vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vcount, vzero, vl);
        int32_t row_matches = 0;
        __riscv_vse32_v_i32m1(&row_matches, red, __riscv_vsetvl_e32m1(1));
        num += (int)row_matches;

        for (int c = c_vec_end; c < limit; ++c) {
            int sum = row0[c] + row0[c + 1] + row1[c] + row1[c + 1];
            if (sum + r + c == k) {
                ++num;
            }
        }
    }

    return num;
}
