/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7269
 * Dataset record id: teacher::codenet_52b46186b6316485_variant_b::grounded_direct_v1
 * sample_id: codenet_52b46186b6316485_variant_b
 * split: test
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
int collect_dense_blocks(int rows, int cols,
                         const int grid[rows][cols],
                         unsigned char mask[rows][cols],
                         int block_sum[],
                         int max_blocks)
{
    int cnt = 0;
    for (int r = 1; r < rows - 1; ++r) {
        for (int c = 1; c < cols - 1; ++c) {
            if (mask[r][c] == 0) {
                int sum3x3 = 0;
                for (int rr = r - 1; rr <= r + 1; ++rr) {
                    for (int cc = c - 1; cc <= c + 1; ++cc) {
                        sum3x3 += grid[rr][cc];
                    }
                }

                int cross = grid[r - 1][c] + grid[r + 1][c] + grid[r][c - 1] + grid[r][c + 1];
                if (sum3x3 > cross * 2) {
                    if (cnt < max_blocks) {
                        block_sum[cnt] = sum3x3;
                    }
                    ++cnt;

                    int row_stride = (r % 4) + 1;
                    int col_stride = (c % 4) + 1;
                    for (int rr = r; rr < rows; rr += row_stride) {
                        for (int cc = c; cc < cols; cc += col_stride) {
                            mask[rr][cc] = 1;
                        }
                    }
                }
            }
        }
    }
    return cnt;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int collect_dense_blocks(int rows, int cols, const int grid[rows][cols], unsigned char mask[rows][cols], int block_sum[], int max_blocks)
{
    int cnt = 0;
    for (int r = 1; r < rows - 1; ++r) {
        int c = 1;
        while (c < cols - 1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));

            const int *row_up = &grid[r - 1][c];
            const int *row_mid = &grid[r][c];
            const int *row_dn = &grid[r + 1][c];

            vint32m1_t up_l = __riscv_vle32_v_i32m1(row_up - 1, vl);
            vint32m1_t up_m = __riscv_vle32_v_i32m1(row_up, vl);
            vint32m1_t up_r = __riscv_vle32_v_i32m1(row_up + 1, vl);

            vint32m1_t md_l = __riscv_vle32_v_i32m1(row_mid - 1, vl);
            vint32m1_t md_m = __riscv_vle32_v_i32m1(row_mid, vl);
            vint32m1_t md_r = __riscv_vle32_v_i32m1(row_mid + 1, vl);

            vint32m1_t dn_l = __riscv_vle32_v_i32m1(row_dn - 1, vl);
            vint32m1_t dn_m = __riscv_vle32_v_i32m1(row_dn, vl);
            vint32m1_t dn_r = __riscv_vle32_v_i32m1(row_dn + 1, vl);

            vint32m1_t sum_top = __riscv_vadd_vv_i32m1(up_l, up_m, vl);
            sum_top = __riscv_vadd_vv_i32m1(sum_top, up_r, vl);

            vint32m1_t sum_mid = __riscv_vadd_vv_i32m1(md_l, md_m, vl);
            sum_mid = __riscv_vadd_vv_i32m1(sum_mid, md_r, vl);

            vint32m1_t sum_bot = __riscv_vadd_vv_i32m1(dn_l, dn_m, vl);
            sum_bot = __riscv_vadd_vv_i32m1(sum_bot, dn_r, vl);

            vint32m1_t sum3 = __riscv_vadd_vv_i32m1(sum_top, sum_mid, vl);
            sum3 = __riscv_vadd_vv_i32m1(sum3, sum_bot, vl);

            vint32m1_t cross = __riscv_vadd_vv_i32m1(up_m, dn_m, vl);
            vint32m1_t lr = __riscv_vadd_vv_i32m1(md_l, md_r, vl);
            cross = __riscv_vadd_vv_i32m1(cross, lr, vl);
            cross = __riscv_vmul_vx_i32m1(cross, 2, vl);

            vbool32_t mcond = __riscv_vmsgt_vv_i32m1_b32(sum3, cross, vl);
            const vuint32m1_t vid = __riscv_vid_v_u32m1(vl);

            for (;;) {
                long idx = __riscv_vfirst_m_b32(mcond, vl);
                if (idx < 0) {
                    break;
                }

                int cc = c + (int)idx;
                if (mask[r][cc] == 0) {
                    const vint32m1_t vsl = __riscv_vslidedown_vx_i32m1(sum3, (size_t)idx, vl);
                    const int sum3x3 = __riscv_vmv_x_s_i32m1_i32(vsl);

                    if (cnt < max_blocks) {
                        block_sum[cnt] = sum3x3;
                    }
                    ++cnt;

                    int row_stride = (r % 4) + 1;
                    int col_stride = (cc % 4) + 1;
                    for (int rr = r; rr < rows; rr += row_stride) {
                        for (int ccc = cc; ccc < cols; ccc += col_stride) {
                            mask[rr][ccc] = 1;
                        }
                    }
                }

                const vbool32_t mmatch = __riscv_vmseq_vx_u32m1_b32(vid, (unsigned)idx, vl);
                mcond = __riscv_vmand_mm_b32(mcond, __riscv_vmnot_m_b32(mmatch, vl), vl);
            }

            c += (int)vl;
        }
    }
    return cnt;
}
