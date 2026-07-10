/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3581
 * Dataset record id: teacher::codenet_8931b468ec7a0828_variant_b::grounded_direct_v1
 * sample_id: codenet_8931b468ec7a0828_variant_b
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
int count_target_2x2_tiles(const int *grid, int rows, int cols, int target_sum) {
    int matches = 0;
    const int block_rows = 8;
    const int block_cols = 16;

    if (grid == 0 || rows < 2 || cols < 2) {
        return 0;
    }

    for (int br = 0; br < rows - 1; br += block_rows) {
        int r_end = br + block_rows;
        if (r_end > rows - 1) {
            r_end = rows - 1;
        }

        for (int bc = 0; bc < cols - 1; bc += block_cols) {
            int c_end = bc + block_cols;
            if (c_end > cols - 1) {
                c_end = cols - 1;
            }

            for (int r = br; r < r_end; ++r) {
                int top = r * cols + bc;
                int bottom = top + cols;

                for (int c = bc; c < c_end; ++c) {
                    int sum = grid[top] + grid[top + 1] + grid[bottom] + grid[bottom + 1];
                    if (sum == target_sum) {
                        ++matches;
                    }
                    ++top;
                    ++bottom;
                }
            }
        }
    }

    return matches;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_target_2x2_tiles(const int *grid, int rows, int cols, int target_sum)
{
    if (grid == 0 || rows < 2 || cols < 2) {
        return 0;
    }

    int matches = 0;
    const int c_limit = cols - 1;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    int step = (int)vlmax;
    vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int r = 0; r < rows - 1; ++r) {
        const int *top = grid + r * cols;
        const int *bottom = top + cols;

        vint32m1_t vcount = vzero;

        int c = 0;
        for (; c + step <= c_limit; c += step) {
            vint32m1_t vtop0 = __riscv_vle32_v_i32m1(top + c, vlmax);
            vint32m1_t vtop1 = __riscv_vle32_v_i32m1(top + c + 1, vlmax);
            vint32m1_t vbot0 = __riscv_vle32_v_i32m1(bottom + c, vlmax);
            vint32m1_t vbot1 = __riscv_vle32_v_i32m1(bottom + c + 1, vlmax);

            vint32m1_t vsum = __riscv_vadd_vv_i32m1(vtop0, vtop1, vlmax);
            vsum = __riscv_vadd_vv_i32m1(vsum, vbot0, vlmax);
            vsum = __riscv_vadd_vv_i32m1(vsum, vbot1, vlmax);

            vbool32_t meq = __riscv_vmseq_vx_i32m1_b32(vsum, target_sum, vlmax);
            vcount = __riscv_vadd_vx_i32m1_m(meq, vcount, 1, vlmax);
        }

        if (c < c_limit) {
            const int rem = c_limit - c;
            vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vid, (unsigned int)rem, vlmax);

            vint32m1_t vtop0 = __riscv_vle32_v_i32m1_m(m, top + c, vlmax);
            vint32m1_t vtop1 = __riscv_vle32_v_i32m1_m(m, top + c + 1, vlmax);
            vint32m1_t vbot0 = __riscv_vle32_v_i32m1_m(m, bottom + c, vlmax);
            vint32m1_t vbot1 = __riscv_vle32_v_i32m1_m(m, bottom + c + 1, vlmax);

            vint32m1_t vsum = __riscv_vadd_vv_i32m1(vtop0, vtop1, vlmax);
            vsum = __riscv_vadd_vv_i32m1(vsum, vbot0, vlmax);
            vsum = __riscv_vadd_vv_i32m1(vsum, vbot1, vlmax);

            vbool32_t meq = __riscv_vmseq_vx_i32m1_b32(vsum, target_sum, vlmax);
            meq = __riscv_vmand_mm_b32(meq, m, vlmax);
            vcount = __riscv_vadd_vx_i32m1_m(meq, vcount, 1, vlmax);
        }

        vint32m1_t row_sum = __riscv_vredsum_vs_i32m1_i32m1(vcount, vzero, vlmax);
        matches += __riscv_vmv_x_s_i32m1_i32(row_sum);
    }

    return matches;
}
