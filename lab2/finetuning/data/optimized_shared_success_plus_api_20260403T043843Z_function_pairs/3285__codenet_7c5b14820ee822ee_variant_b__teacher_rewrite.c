/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3285
 * Dataset record id: teacher::codenet_7c5b14820ee822ee_variant_b::grounded_direct_v1
 * sample_id: codenet_7c5b14820ee822ee_variant_b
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
int count_target_2x2_blocks(const int *grid, int rows, int cols, int target, int block_rows, int block_cols) {
    if (grid == 0 || rows < 2 || cols < 2) {
        return 0;
    }

    if (block_rows <= 0) {
        block_rows = 8;
    }
    if (block_cols <= 0) {
        block_cols = 8;
    }

    int count = 0;

    for (int br = 0; br < rows - 1; br += block_rows) {
        int r_stop = br + block_rows;
        if (r_stop > rows - 1) {
            r_stop = rows - 1;
        }

        for (int bc = 0; bc < cols - 1; bc += block_cols) {
            int c_stop = bc + block_cols;
            if (c_stop > cols - 1) {
                c_stop = cols - 1;
            }

            for (int r = br; r < r_stop; ++r) {
                const int *top = grid + r * cols;
                const int *bottom = top + cols;

                for (int c = bc; c < c_stop; ++c) {
                    int sum = top[c] + top[c + 1] + bottom[c] + bottom[c + 1];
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
int count_target_2x2_blocks(const int *grid, int rows, int cols, int target, int block_rows, int block_cols)
{
    if (grid == 0 || rows < 2 || cols < 2) {
        return 0;
    }

    if (block_rows <= 0) {
        block_rows = 8;
    }
    if (block_cols <= 0) {
        block_cols = 8;
    }

    int count = 0;

    for (int br = 0; br < rows - 1; br += block_rows) {
        int r_stop = br + block_rows;
        if (r_stop > rows - 1) {
            r_stop = rows - 1;
        }

        for (int bc = 0; bc < cols - 1; bc += block_cols) {
            int c_stop = bc + block_cols;
            if (c_stop > cols - 1) {
                c_stop = cols - 1;
            }

            const int blocks_in_blk = c_stop - bc;
            const size_t vlmax = __riscv_vsetvl_e32m1((size_t)blocks_in_blk);
            const vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
            const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);

            for (int r = br; r < r_stop; ++r) {
                const int *top = grid + r * cols;
                const int *bottom = top + cols;

                vint32m1_t vcnt = vzero;

                for (int c = bc; c < c_stop; c += (int)vlmax) {
                    const int rem = c_stop - c;
                    const vbool32_t m =
                        __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)rem, vlmax);

                    const vint32m1_t vtop0 = __riscv_vle32_v_i32m1_m(m, top + c, vlmax);
                    const vint32m1_t vtop1 = __riscv_vle32_v_i32m1_m(m, top + c + 1, vlmax);
                    const vint32m1_t vbot0 = __riscv_vle32_v_i32m1_m(m, bottom + c, vlmax);
                    const vint32m1_t vbot1 = __riscv_vle32_v_i32m1_m(m, bottom + c + 1, vlmax);

                    vint32m1_t vsum = __riscv_vadd_vv_i32m1(vtop0, vtop1, vlmax);
                    vsum = __riscv_vadd_vv_i32m1(vsum, vbot0, vlmax);
                    vsum = __riscv_vadd_vv_i32m1(vsum, vbot1, vlmax);

                    vbool32_t meq = __riscv_vmseq_vx_i32m1_b32(vsum, target, vlmax);
                    meq = __riscv_vmand_mm_b32(meq, m, vlmax);
                    vcnt = __riscv_vadd_vx_i32m1_m(meq, vcnt, 1, vlmax);
                }

                count += __riscv_vmv_x_s_i32m1_i32(
                    __riscv_vredsum_vs_i32m1_i32m1(vcnt, vzero, vlmax));
            }
        }
    }

    return count;
}
