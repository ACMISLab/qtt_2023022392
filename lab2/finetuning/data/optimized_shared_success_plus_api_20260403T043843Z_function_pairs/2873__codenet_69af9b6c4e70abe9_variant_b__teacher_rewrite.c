/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2873
 * Dataset record id: teacher::codenet_69af9b6c4e70abe9_variant_b::grounded_direct_v1
 * sample_id: codenet_69af9b6c4e70abe9_variant_b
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
int count_block4_matches(const int *matrix, int rows, int cols, int target, int *row_hits) {
    int total = 0;

    if (row_hits) {
        for (int r = 0; r < rows; ++r) {
            row_hits[r] = 0;
        }
    }

    if (!matrix || rows < 2 || cols < 2) {
        return 0;
    }

    for (int r = 0; r < rows - 1; ++r) {
        int local_hits = 0;
        for (int c = 0; c < cols - 1; ++c) {
            int block_sum = 0;
            for (int dr = 0; dr < 2; ++dr) {
                const int *p = matrix + (r + dr) * cols + c;
                for (int dc = 0; dc < 2; ++dc) {
                    block_sum += p[dc];
                }
            }
            if (block_sum == target) {
                ++local_hits;
            }
        }
        if (row_hits) {
            row_hits[r] = local_hits;
        }
        total += local_hits;
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_block4_matches(const int *matrix, int rows, int cols, int target, int *row_hits)
{
    int total = 0;

    if (row_hits) {
        for (int r = 0; r < rows; ++r) {
            row_hits[r] = 0;
        }
    }

    if (!matrix || rows < 2 || cols < 2) {
        return 0;
    }

    const int blocks_per_row = cols - 1;
    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)blocks_per_row);
    const vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int r = 0; r < rows - 1; ++r) {
        const int32_t *row0 = (const int32_t *)(matrix + r * cols);
        const int32_t *row1 = (const int32_t *)(matrix + (r + 1) * cols);

        vint32m1_t vcnt = vzero;
        for (int c = 0; c < blocks_per_row; c += (int)vlmax) {
            const int rem = blocks_per_row - c;
            const vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)rem, vlmax);

            const vint32m1_t v00 = __riscv_vle32_v_i32m1_m(m, row0 + c, vlmax);
            const vint32m1_t v01 = __riscv_vle32_v_i32m1_m(m, row0 + c + 1, vlmax);
            const vint32m1_t v10 = __riscv_vle32_v_i32m1_m(m, row1 + c, vlmax);
            const vint32m1_t v11 = __riscv_vle32_v_i32m1_m(m, row1 + c + 1, vlmax);

            vint32m1_t vsum = __riscv_vadd_vv_i32m1(v00, v01, vlmax);
            vsum = __riscv_vadd_vv_i32m1(vsum, v10, vlmax);
            vsum = __riscv_vadd_vv_i32m1(vsum, v11, vlmax);

            vbool32_t meq = __riscv_vmseq_vx_i32m1_b32(vsum, target, vlmax);
            meq = __riscv_vmand_mm_b32(meq, m, vlmax);
            vcnt = __riscv_vadd_vx_i32m1_m(meq, vcnt, 1, vlmax);
        }

        const int local_hits =
            __riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m1_i32m1(vcnt, vzero, vlmax));

        if (row_hits) {
            row_hits[r] = local_hits;
        }
        total += local_hits;
    }

    return total;
}
