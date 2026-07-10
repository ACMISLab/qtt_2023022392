/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3010
 * Dataset record id: teacher::codenet_6fa8db08d9bbe732_variant_b::grounded_direct_v1
 * sample_id: codenet_6fa8db08d9bbe732_variant_b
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
int block_min_swap_and_accumulate(int *matrix, int rows, int cols, int block_h, int block_w, long long *block_sums) {
    if (!matrix || rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) {
        return 0;
    }

    int swap_count = 0;
    int blocks_per_row = (cols + block_w - 1) / block_w;

    for (int br = 0; br < rows; br += block_h) {
        for (int bc = 0; bc < cols; bc += block_w) {
            int r_end = br + block_h;
            int c_end = bc + block_w;
            if (r_end > rows) r_end = rows;
            if (c_end > cols) c_end = cols;

            int min_r = br;
            int min_c = bc;
            long long local_sum = 0;

            for (int r = br; r < r_end; ++r) {
                int base = r * cols;
                for (int c = bc; c < c_end; ++c) {
                    int idx = base + c;
                    int v = matrix[idx];
                    local_sum += v;

                    int current_min = matrix[min_r * cols + min_c];
                    if (v < current_min) {
                        min_r = r;
                        min_c = c;
                    }
                }
            }

            int anchor_idx = br * cols + bc;
            int min_idx = min_r * cols + min_c;
            if (anchor_idx != min_idx) {
                int tmp = matrix[anchor_idx];
                matrix[anchor_idx] = matrix[min_idx];
                matrix[min_idx] = tmp;
                swap_count++;
            }

            if (block_sums) {
                int block_id = (br / block_h) * blocks_per_row + (bc / block_w);
                block_sums[block_id] = local_sum;
            }
        }
    }

    return swap_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int block_min_swap_and_accumulate(int *matrix, int rows, int cols, int block_h, int block_w, long long *block_sums)
{
    if (!matrix || rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) {
        return 0;
    }

    int swap_count = 0;
    int blocks_per_row = (cols + block_w - 1) / block_w;

    for (int br = 0; br < rows; br += block_h) {
        for (int bc = 0; bc < cols; bc += block_w) {
            int r_end = br + block_h;
            int c_end = bc + block_w;
            if (r_end > rows) r_end = rows;
            if (c_end > cols) c_end = cols;

            int block_cols = c_end - bc;
            int anchor_idx = br * cols + bc;
            int anchor_val = matrix[anchor_idx];

            size_t vlmax = __riscv_vsetvl_e32m1((size_t)block_cols);
            vint64m2_t vsum64 = __riscv_vmv_v_x_i64m2(0, vlmax);
            vint32m1_t vmin_val = __riscv_vmv_v_x_i32m1(anchor_val, vlmax);
            vuint32m1_t vmin_idx = __riscv_vmv_v_x_u32m1(0, vlmax);

            for (int r = br; r < r_end; ++r) {
                int base = r * cols;
                int rel_row = (r - br) * block_cols;
                for (int c = bc; c < c_end;) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(c_end - c));
                    vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(matrix + base + c), vl);

                    vint64m2_t vwide = __riscv_vwadd_vx_i64m2(v, 0, vl);
                    vsum64 = __riscv_vadd_vv_i64m2(vsum64, vwide, vl);

                    vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
                    vuint32m1_t vidx = __riscv_vadd_vx_u32m1(vid, (uint32_t)(rel_row + (c - bc)), vl);
                    vbool32_t m_lt = __riscv_vmslt_vv_i32m1_b32(v, vmin_val, vl);
                    vmin_val = __riscv_vmerge_vvm_i32m1(vmin_val, v, m_lt, vl);
                    vmin_idx = __riscv_vmerge_vvm_u32m1(vmin_idx, vidx, m_lt, vl);

                    c += (int)vl;
                }
            }

            vint64m1_t vzero64 = __riscv_vmv_v_x_i64m1(0, 1);
            vint64m1_t vsum_red = __riscv_vredsum_vs_i64m2_i64m1(vsum64, vzero64, vlmax);
            long long local_sum = (long long)__riscv_vmv_x_s_i64m1_i64(vsum_red);

            vint32m1_t vinit_min = __riscv_vmv_v_x_i32m1(0x7fffffff, vlmax);
            vint32m1_t vred_min = __riscv_vredmin_vs_i32m1_i32m1(vmin_val, vinit_min, vlmax);
            int min_val = __riscv_vmv_x_s_i32m1_i32(vred_min);

            vbool32_t m_eq = __riscv_vmseq_vx_i32m1_b32(vmin_val, min_val, vlmax);
            vbool32_t m_ne = __riscv_vmnot_m_b32(m_eq, vlmax);
            vuint32m1_t vidx_masked = __riscv_vmerge_vxm_u32m1(vmin_idx, 0xffffffffu, m_ne, vlmax);
            vuint32m1_t vinit_idx = __riscv_vmv_v_x_u32m1(0xffffffffu, vlmax);
            vuint32m1_t vred_idx = __riscv_vredminu_vs_u32m1_u32m1(vidx_masked, vinit_idx, vlmax);
            uint32_t min_idx_rel = __riscv_vmv_x_s_u32m1_u32(vred_idx);

            int min_r = br + (int)(min_idx_rel / (uint32_t)block_cols);
            int min_c = bc + (int)(min_idx_rel % (uint32_t)block_cols);
            int min_idx = min_r * cols + min_c;

            if (anchor_idx != min_idx) {
                int tmp = matrix[anchor_idx];
                matrix[anchor_idx] = matrix[min_idx];
                matrix[min_idx] = tmp;
                swap_count++;
            }

            if (block_sums) {
                int block_id = (br / block_h) * blocks_per_row + (bc / block_w);
                block_sums[block_id] = local_sum;
            }
        }
    }

    return swap_count;
}
