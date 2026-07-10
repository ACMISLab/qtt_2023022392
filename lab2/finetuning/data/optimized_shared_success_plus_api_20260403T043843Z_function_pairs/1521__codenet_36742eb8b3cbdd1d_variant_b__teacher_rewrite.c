/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1521
 * Dataset record id: teacher::codenet_36742eb8b3cbdd1d_variant_b::grounded_direct_v1
 * sample_id: codenet_36742eb8b3cbdd1d_variant_b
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
int select_triplet_hotspot(const int *matrix, int rows, int cols, int x, int y, int z, int *best_row, int *best_col) {
    int r, col, dr, dc;
    int found = 0;
    long long best_score = 0;

    if (matrix == 0 || rows < 3 || cols < 3) {
        return 0;
    }

    for (r = 1; r < rows - 1; ++r) {
        int row_base = r * cols;
        for (col = 1; col < cols - 1; ++col) {
            int center = row_base + col;
            if (matrix[center - 1] == x && matrix[center] == y && matrix[center + 1] == z) {
                long long score = 0;
                for (dr = -1; dr <= 1; ++dr) {
                    int base = (r + dr) * cols + (col - 1);
                    for (dc = 0; dc < 3; ++dc) {
                        score += matrix[base + dc];
                    }
                }

                if (!found || score > best_score) {
                    best_score = score;
                    found = 1;
                    if (best_row) {
                        *best_row = r;
                    }
                    if (best_col) {
                        *best_col = col;
                    }
                }
            }
        }
    }

    return found;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int select_triplet_hotspot(const int *matrix, int rows, int cols, int x, int y, int z, int *best_row, int *best_col)
{
    if (matrix == 0 || rows < 3 || cols < 3) {
        return 0;
    }

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)(cols - 2));
    const vuint32m1_t vmax_u32 = __riscv_vmv_v_x_u32m1(0xffffffffu, vlmax);
    const vint32m1_t vmin_i32 = __riscv_vmv_v_x_i32m1((int32_t)0x80000000u, vlmax);

    vint32m1_t vbest_score = __riscv_vmv_v_x_i32m1(0, vlmax);
    vuint32m1_t vbest_pos = vmax_u32;

    for (int r = 1; r < rows - 1; ++r) {
        const int *row_m1 = matrix + (r - 1) * cols;
        const int *row_0  = matrix + r * cols;
        const int *row_p1 = matrix + (r + 1) * cols;

        int col = 1;
        while (col < cols - 1) {
            size_t remaining = (size_t)(cols - 1 - col);
            size_t vl = __riscv_vsetvl_e32m1(remaining);

            const int32_t *b0 = (const int32_t *)(row_m1 + (col - 1));
            const int32_t *b1 = (const int32_t *)(row_0  + (col - 1));
            const int32_t *b2 = (const int32_t *)(row_p1 + (col - 1));

            vint32m1_t r0_l = __riscv_vle32_v_i32m1(b0, vl);
            vint32m1_t r0_m = __riscv_vle32_v_i32m1(b0 + 1, vl);
            vint32m1_t r0_r = __riscv_vle32_v_i32m1(b0 + 2, vl);

            vint32m1_t r1_l = __riscv_vle32_v_i32m1(b1, vl);
            vint32m1_t r1_m = __riscv_vle32_v_i32m1(b1 + 1, vl);
            vint32m1_t r1_r = __riscv_vle32_v_i32m1(b1 + 2, vl);

            vint32m1_t r2_l = __riscv_vle32_v_i32m1(b2, vl);
            vint32m1_t r2_m = __riscv_vle32_v_i32m1(b2 + 1, vl);
            vint32m1_t r2_r = __riscv_vle32_v_i32m1(b2 + 2, vl);

            vint32m1_t s0 = __riscv_vadd_vv_i32m1(r0_l, r0_m, vl);
            s0 = __riscv_vadd_vv_i32m1(s0, r0_r, vl);

            vint32m1_t s1 = __riscv_vadd_vv_i32m1(r1_l, r1_m, vl);
            s1 = __riscv_vadd_vv_i32m1(s1, r1_r, vl);

            vint32m1_t s2 = __riscv_vadd_vv_i32m1(r2_l, r2_m, vl);
            s2 = __riscv_vadd_vv_i32m1(s2, r2_r, vl);

            vint32m1_t score_v = __riscv_vadd_vv_i32m1(s0, s1, vl);
            score_v = __riscv_vadd_vv_i32m1(score_v, s2, vl);

            vbool32_t mx = __riscv_vmseq_vx_i32m1_b32(r1_l, x, vl);
            vbool32_t my = __riscv_vmseq_vx_i32m1_b32(r1_m, y, vl);
            vbool32_t mz = __riscv_vmseq_vx_i32m1_b32(r1_r, z, vl);
            vbool32_t mmatch = __riscv_vmand_mm_b32(__riscv_vmand_mm_b32(mx, my, vl), mz, vl);

            uint32_t base_center = (uint32_t)(r * cols + col);
            vuint32m1_t vpos = __riscv_vadd_vx_u32m1(__riscv_vid_v_u32m1(vl), base_center, vl);

            vbool32_t mno_prev = __riscv_vmseq_vx_u32m1_b32(vbest_pos, 0xffffffffu, vl);
            vbool32_t mscore_gt = __riscv_vmslt_vv_i32m1_b32(vbest_score, score_v, vl);
            vbool32_t mupdate = __riscv_vmand_mm_b32(mmatch, __riscv_vmor_mm_b32(mno_prev, mscore_gt, vl), vl);

            vbest_score = __riscv_vmerge_vvm_i32m1(vbest_score, score_v, mupdate, vl);
            vbest_pos = __riscv_vmerge_vvm_u32m1(vbest_pos, vpos, mupdate, vl);

            col += (int)vl;
        }
    }

    vbool32_t mvalid = __riscv_vmsne_vx_u32m1_b32(vbest_pos, 0xffffffffu, vlmax);
    vint32m1_t vscore_sel = __riscv_vmerge_vvm_i32m1(vmin_i32, vbest_score, mvalid, vlmax);
    int32_t best_score = __riscv_vmv_x_s_i32m1_i32(__riscv_vredmax_vs_i32m1_i32m1(vscore_sel, vmin_i32, vlmax));

    vbool32_t meq = __riscv_vmseq_vx_i32m1_b32(vscore_sel, best_score, vlmax);
    vuint32m1_t vpos_sel = __riscv_vmerge_vvm_u32m1(vmax_u32, vbest_pos, meq, vlmax);
    uint32_t best_pos = __riscv_vmv_x_s_u32m1_u32(__riscv_vredminu_vs_u32m1_u32m1(vpos_sel, vmax_u32, vlmax));
    if (best_pos == 0xffffffffu) {
        return 0;
    }

    if (best_row) {
        *best_row = (int)(best_pos / (uint32_t)cols);
    }
    if (best_col) {
        *best_col = (int)(best_pos % (uint32_t)cols);
    }
    return 1;
}
