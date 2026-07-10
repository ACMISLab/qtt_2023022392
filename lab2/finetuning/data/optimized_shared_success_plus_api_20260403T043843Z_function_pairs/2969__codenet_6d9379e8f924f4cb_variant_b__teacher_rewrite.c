/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2969
 * Dataset record id: teacher::codenet_6d9379e8f924f4cb_variant_b::grounded_direct_v1
 * sample_id: codenet_6d9379e8f924f4cb_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
 * profile_bucket: mat2d_fp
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
void build_heavy_neighbor_map(int rows, int cols,
                              const float grid[rows][cols],
                              int heavy_r[rows][cols],
                              int heavy_c[rows][cols]) {
    const int dr[8] = {-1, -1, -1, 0, 0, 1, 1, 1};
    const int dc[8] = {-1, 0, 1, -1, 1, -1, 0, 1};

    for (int br = 0; br < rows; br += 4) {
        int r_end = br + 4;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int bc = 0; bc < cols; bc += 4) {
            int c_end = bc + 4;
            if (c_end > cols) {
                c_end = cols;
            }

            for (int r = br; r < r_end; ++r) {
                for (int c = bc; c < c_end; ++c) {
                    float best_score = -1.0e30f;
                    float best_center = -1.0e30f;
                    int best_nr = -1;
                    int best_nc = -1;

                    for (int k = 0; k < 8; ++k) {
                        int nr = r + dr[k];
                        int nc = c + dc[k];
                        if ((unsigned)nr >= (unsigned)rows || (unsigned)nc >= (unsigned)cols) {
                            continue;
                        }

                        float score = 0.0f;
                        for (int rr = nr - 1; rr <= nr + 1; ++rr) {
                            if ((unsigned)rr >= (unsigned)rows) {
                                continue;
                            }
                            const float *row_ptr = grid[rr];
                            for (int cc = nc - 1; cc <= nc + 1; ++cc) {
                                if ((unsigned)cc < (unsigned)cols) {
                                    score += row_ptr[cc];
                                }
                            }
                        }

                        float center = grid[nr][nc];
                        if (score > best_score || (score == best_score && center > best_center)) {
                            best_score = score;
                            best_center = center;
                            best_nr = nr;
                            best_nc = nc;
                        }
                    }

                    heavy_r[r][c] = best_nr;
                    heavy_c[r][c] = best_nc;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void build_heavy_neighbor_map(int rows, int cols, const float grid[rows][cols], int heavy_r[rows][cols], int heavy_c[rows][cols])
{
    const int dr[8] = {-1, -1, -1, 0, 0, 1, 1, 1};
    const int dc[8] = {-1, 0, 1, -1, 1, -1, 0, 1};

    for (int r = 0; r < rows; ++r) {
        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));

            vfloat32m1_t v_best_score = __riscv_vfmv_v_f_f32m1(-1.0e30f, vl);
            vfloat32m1_t v_best_center = __riscv_vfmv_v_f_f32m1(-1.0e30f, vl);
            vint32m1_t v_best_nr = __riscv_vmv_v_x_i32m1(-1, vl);
            vint32m1_t v_best_nc = __riscv_vmv_v_x_i32m1(-1, vl);

            vfloat32m1_t v_zero_f = __riscv_vfmv_v_f_f32m1(0.0f, vl);
            vint32m1_t v_zero_i = __riscv_vmv_v_x_i32m1(0, vl);
            vuint32m1_t v_col_u = __riscv_vadd_vx_u32m1(__riscv_vid_v_u32m1(vl), (uint32_t)c, vl);
            vint32m1_t v_col = __riscv_vreinterpret_v_u32m1_i32m1(v_col_u);

            for (int k = 0; k < 8; ++k) {
                int nr = r + dr[k];
                if ((unsigned)nr >= (unsigned)rows) {
                    continue;
                }

                int dc_k = dc[k];
                vint32m1_t v_nc = __riscv_vadd_vx_i32m1(v_col, dc_k, vl);
                vuint32m1_t v_nc_u = __riscv_vreinterpret_v_i32m1_u32m1(v_nc);
                vbool32_t m_nc_valid = __riscv_vmsltu_vx_u32m1_b32(v_nc_u, (uint32_t)cols, vl);

                vfloat32m1_t v_score = v_zero_f;
                for (int rr = nr - 1; rr <= nr + 1; ++rr) {
                    if ((unsigned)rr >= (unsigned)rows) {
                        continue;
                    }
                    const float *row_ptr = grid[rr];

                    for (int dcol = -1; dcol <= 1; ++dcol) {
                        vint32m1_t v_cc = __riscv_vadd_vx_i32m1(v_nc, dcol, vl);
                        vuint32m1_t v_cc_u = __riscv_vreinterpret_v_i32m1_u32m1(v_cc);
                        vbool32_t m_cc_valid = __riscv_vmsltu_vx_u32m1_b32(v_cc_u, (uint32_t)cols, vl);

                        vint32m1_t v_cc_safe = __riscv_vmerge_vvm_i32m1(v_zero_i, v_cc, m_cc_valid, vl);
                        vuint32m1_t v_idx = __riscv_vsll_vx_u32m1(__riscv_vreinterpret_v_i32m1_u32m1(v_cc_safe), 2, vl);
                        vfloat32m1_t v_val = __riscv_vluxei32_v_f32m1(row_ptr, v_idx, vl);
                        v_val = __riscv_vmerge_vvm_f32m1(v_zero_f, v_val, m_cc_valid, vl);
                        v_score = __riscv_vfadd_vv_f32m1(v_score, v_val, vl);
                    }
                }

                vint32m1_t v_nc_safe = __riscv_vmerge_vvm_i32m1(v_zero_i, v_nc, m_nc_valid, vl);
                vuint32m1_t v_nc_idx = __riscv_vsll_vx_u32m1(__riscv_vreinterpret_v_i32m1_u32m1(v_nc_safe), 2, vl);
                vfloat32m1_t v_center = __riscv_vluxei32_v_f32m1(grid[nr], v_nc_idx, vl);
                v_center = __riscv_vmerge_vvm_f32m1(__riscv_vfmv_v_f_f32m1(-1.0e30f, vl), v_center, m_nc_valid, vl);

                vbool32_t m_score_gt = __riscv_vmfgt_vv_f32m1_b32(v_score, v_best_score, vl);
                vbool32_t m_score_eq = __riscv_vmfeq_vv_f32m1_b32(v_score, v_best_score, vl);
                vbool32_t m_center_gt = __riscv_vmfgt_vv_f32m1_b32(v_center, v_best_center, vl);

                vbool32_t m_update = __riscv_vmor_mm_b32(m_score_gt, __riscv_vmand_mm_b32(m_score_eq, m_center_gt, vl), vl);
                m_update = __riscv_vmand_mm_b32(m_update, m_nc_valid, vl);

                v_best_score = __riscv_vmerge_vvm_f32m1(v_best_score, v_score, m_update, vl);
                v_best_center = __riscv_vmerge_vvm_f32m1(v_best_center, v_center, m_update, vl);
                v_best_nr = __riscv_vmerge_vxm_i32m1(v_best_nr, nr, m_update, vl);
                v_best_nc = __riscv_vmerge_vvm_i32m1(v_best_nc, v_nc, m_update, vl);
            }

            __riscv_vse32_v_i32m1((int32_t *)&heavy_r[r][c], v_best_nr, vl);
            __riscv_vse32_v_i32m1((int32_t *)&heavy_c[r][c], v_best_nc, vl);
            c += (int)vl;
        }
    }
}
