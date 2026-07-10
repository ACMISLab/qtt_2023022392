/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4676
 * Dataset record id: teacher::codenet_b51ae7b5c4e342f2_variant_a::grounded_direct_v1
 * sample_id: codenet_b51ae7b5c4e342f2_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
int fuse_strided_path_cost(const int *grid, int rows, int cols, int grid_stride,
                           const int *move_cost, int move_rows, int move_cols,
                           int *dp, int *next_dp) {
    if (!grid || !move_cost || !dp || !next_dp) return -1;
    if (rows <= 0 || cols <= 0 || grid_stride < cols) return -1;
    if (move_rows <= 0 || move_cols <= 0) return -1;

    const int *first_row = grid;
    for (int j = 0; j < cols; ++j) {
        dp[j] = first_row[j];
    }

    const int inf = 0x3f3f3f3f;

    for (int i = 1; i < rows; ++i) {
        const int *prev_row = grid + (i - 1) * grid_stride;
        const int *curr_row = grid + i * grid_stride;

        for (int z = 0; z < cols; ++z) {
            next_dp[z] = inf;
        }

        for (int j = 0; j < cols; ++j) {
            int mv_r = prev_row[j] % move_rows;
            if (mv_r < 0) {
                mv_r += move_rows;
            }

            int base_cost = dp[j];
            for (int z = 0; z < cols; ++z) {
                int mv_c = z % move_cols;
                int candidate = base_cost + move_cost[mv_r * move_cols + mv_c] + curr_row[z];

                if (z > j && curr_row[z] > prev_row[j]) {
                    candidate += z - j;
                } else if (z < j && curr_row[z] < prev_row[j]) {
                    candidate += 1;
                }

                if (candidate < next_dp[z]) {
                    next_dp[z] = candidate;
                }
            }
        }

        for (int z = 0; z < cols; ++z) {
            dp[z] = next_dp[z];
        }
    }

    int best = dp[0];
    for (int z = 2; z < cols; z += 2) {
        if (dp[z] < best) {
            best = dp[z];
        }
    }
    for (int z = 1; z < cols; z += 2) {
        if (dp[z] < best) {
            best = dp[z];
        }
    }

    return best;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int fuse_strided_path_cost(const int *grid, int rows, int cols, int grid_stride,
                           const int *move_cost, int move_rows, int move_cols,
                           int *dp, int *next_dp)
{
    if (!grid || !move_cost || !dp || !next_dp) return -1;
    if (rows <= 0 || cols <= 0 || grid_stride < cols) return -1;
    if (move_rows <= 0 || move_cols <= 0) return -1;

    const int *first_row = grid;
    for (int z = 0; z < cols; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - z));
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(first_row + z), vl);
        __riscv_vse32_v_i32m1((int32_t *)(dp + z), v, vl);
        z += (int)vl;
    }

    const int inf = 0x3f3f3f3f;

    for (int i = 1; i < rows; ++i) {
        const int *prev_row = grid + (i - 1) * grid_stride;
        const int *curr_row = grid + i * grid_stride;

        for (int z = 0; z < cols; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - z));
            vint32m1_t vinf = __riscv_vmv_v_x_i32m1(inf, vl);
            __riscv_vse32_v_i32m1((int32_t *)(next_dp + z), vinf, vl);
            z += (int)vl;
        }

        size_t vl = __riscv_vsetvl_e32m1((size_t)cols);
        int vl_i = (int)vl;
        int full_cols = (cols / vl_i) * vl_i;
        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vmcols = __riscv_vmv_v_x_u32m1((unsigned int)move_cols, vl);

        for (int j = 0; j < cols; ++j) {
            int mv_r = prev_row[j] % move_rows;
            if (mv_r < 0) mv_r += move_rows;

            int base_cost = dp[j];
            int prev_val = prev_row[j];
            const int *move_row = move_cost + mv_r * move_cols;

            for (int z = 0; z < full_cols; z += vl_i) {
                vuint32m1_t vpos_u = __riscv_vadd_vx_u32m1(vid, (unsigned int)z, vl);
                vint32m1_t vpos = __riscv_vreinterpret_v_u32m1_i32m1(vpos_u);

                vint32m1_t vcurr = __riscv_vle32_v_i32m1((const int32_t *)(curr_row + z), vl);

                vuint32m1_t vmod = __riscv_vremu_vv_u32m1(vpos_u, vmcols, vl);
                vuint32m1_t bindex = __riscv_vsll_vx_u32m1(vmod, 2, vl);
                vint32m1_t vmove = __riscv_vloxei32_v_i32m1((const int32_t *)move_row, bindex, vl);

                vint32m1_t cand = __riscv_vadd_vv_i32m1(vcurr, vmove, vl);
                cand = __riscv_vadd_vx_i32m1(cand, base_cost, vl);

                vbool32_t gt_j = __riscv_vmsgt_vx_i32m1_b32(vpos, j, vl);
                vbool32_t lt_j = __riscv_vmslt_vx_i32m1_b32(vpos, j, vl);

                vbool32_t curr_gt = __riscv_vmsgt_vx_i32m1_b32(vcurr, prev_val, vl);
                vbool32_t curr_lt = __riscv_vmslt_vx_i32m1_b32(vcurr, prev_val, vl);

                vbool32_t add_diff = __riscv_vmand_mm_b32(gt_j, curr_gt, vl);
                vbool32_t add_one = __riscv_vmand_mm_b32(lt_j, curr_lt, vl);

                vint32m1_t diff = __riscv_vsub_vx_i32m1(vpos, j, vl);
                vint32m1_t cand_diff = __riscv_vadd_vv_i32m1(cand, diff, vl);
                cand = __riscv_vmerge_vvm_i32m1(cand, cand_diff, add_diff, vl);

                vint32m1_t cand_one = __riscv_vadd_vx_i32m1(cand, 1, vl);
                cand = __riscv_vmerge_vvm_i32m1(cand, cand_one, add_one, vl);

                vint32m1_t vbest = __riscv_vle32_v_i32m1((const int32_t *)(next_dp + z), vl);
                vbool32_t better = __riscv_vmslt_vv_i32m1_b32(cand, vbest, vl);
                vbest = __riscv_vmerge_vvm_i32m1(vbest, cand, better, vl);
                __riscv_vse32_v_i32m1((int32_t *)(next_dp + z), vbest, vl);
            }

            for (int z = full_cols; z < cols; ++z) {
                int mv_c = z % move_cols;
                int candidate = base_cost + move_row[mv_c] + curr_row[z];
                if (z > j && curr_row[z] > prev_val) {
                    candidate += z - j;
                } else if (z < j && curr_row[z] < prev_val) {
                    candidate += 1;
                }
                if (candidate < next_dp[z]) {
                    next_dp[z] = candidate;
                }
            }
        }

        for (int z = 0; z < cols; ) {
            size_t vl2 = __riscv_vsetvl_e32m1((size_t)(cols - z));
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(next_dp + z), vl2);
            __riscv_vse32_v_i32m1((int32_t *)(dp + z), v, vl2);
            z += (int)vl2;
        }
    }

    int best = dp[0];
    for (int z = 2; z < cols; z += 2) {
        if (dp[z] < best) {
            best = dp[z];
        }
    }
    for (int z = 1; z < cols; z += 2) {
        if (dp[z] < best) {
            best = dp[z];
        }
    }

    return best;
}
