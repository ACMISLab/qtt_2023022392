/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4890
 * Dataset record id: teacher::codenet_bf872f0a45d05652_variant_b::grounded_direct_v1
 * sample_id: codenet_bf872f0a45d05652_variant_b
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
int count_target_2x2_blocks_blocked(int rows, int cols, const int matrix[rows][cols], int target) {
    int result = 0;
    if (rows < 2 || cols < 2) {
        return 0;
    }

    for (int block_r = 0; block_r < rows - 1; block_r += 4) {
        int r_end = block_r + 4;
        if (r_end > rows - 1) {
            r_end = rows - 1;
        }

        for (int block_c = 0; block_c < cols - 1; block_c += 4) {
            int c_end = block_c + 4;
            if (c_end > cols - 1) {
                c_end = cols - 1;
            }

            for (int r = block_r; r < r_end; ++r) {
                for (int c = block_c; c < c_end; ++c) {
                    int sum = matrix[r][c] + matrix[r][c + 1] + matrix[r + 1][c] + matrix[r + 1][c + 1];
                    if (sum == target) {
                        ++result;
                    }
                }
            }
        }
    }

    return result;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_target_2x2_blocks_blocked(int rows, int cols, const int matrix[rows][cols], int target)
{
    if (rows < 2 || cols < 2) {
        return 0;
    }

    const int nrows = rows - 1;
    const int ncols = cols - 1;

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    const vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vacc = vzero;

    for (int r = 0; r < nrows; ++r) {
        const int *row0 = matrix[r];
        const int *row1 = matrix[r + 1];

        int c = 0;
        for (; c + (int)vlmax <= ncols; c += (int)vlmax) {
            const vint32m1_t top0 = __riscv_vle32_v_i32m1(&row0[c], vlmax);
            const vint32m1_t top1 = __riscv_vle32_v_i32m1(&row0[c + 1], vlmax);
            const vint32m1_t bot0 = __riscv_vle32_v_i32m1(&row1[c], vlmax);
            const vint32m1_t bot1 = __riscv_vle32_v_i32m1(&row1[c + 1], vlmax);

            vint32m1_t sum = __riscv_vadd_vv_i32m1(top0, top1, vlmax);
            sum = __riscv_vadd_vv_i32m1(sum, bot0, vlmax);
            sum = __riscv_vadd_vv_i32m1(sum, bot1, vlmax);

            const vbool32_t meq = __riscv_vmseq_vx_i32m1_b32(sum, target, vlmax);
            vacc = __riscv_vadd_vx_i32m1_m(meq, vacc, 1, vlmax);
        }

        const int rem = ncols - c;
        if (rem > 0) {
            const vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vid, (unsigned)rem, vlmax);

            const vint32m1_t top0 = __riscv_vle32_v_i32m1_m(m, &row0[c], vlmax);
            const vint32m1_t top1 = __riscv_vle32_v_i32m1_m(m, &row0[c + 1], vlmax);
            const vint32m1_t bot0 = __riscv_vle32_v_i32m1_m(m, &row1[c], vlmax);
            const vint32m1_t bot1 = __riscv_vle32_v_i32m1_m(m, &row1[c + 1], vlmax);

            vint32m1_t sum = __riscv_vadd_vv_i32m1(top0, top1, vlmax);
            sum = __riscv_vadd_vv_i32m1(sum, bot0, vlmax);
            sum = __riscv_vadd_vv_i32m1(sum, bot1, vlmax);

            vbool32_t meq = __riscv_vmseq_vx_i32m1_b32(sum, target, vlmax);
            meq = __riscv_vmand_mm_b32(meq, m, vlmax);
            vacc = __riscv_vadd_vx_i32m1_m(meq, vacc, 1, vlmax);
        }
    }

    const vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(red);
}
