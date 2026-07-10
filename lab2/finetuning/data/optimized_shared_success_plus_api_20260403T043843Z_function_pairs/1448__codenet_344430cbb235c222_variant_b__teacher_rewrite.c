/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1448
 * Dataset record id: teacher::codenet_344430cbb235c222_variant_b::grounded_direct_v1
 * sample_id: codenet_344430cbb235c222_variant_b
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
int relax_weighted_grid_blocked(const int *weights, int rows, int cols, int passes, int inf, int *dist, int *buffer)
{
    if (weights == 0 || dist == 0 || buffer == 0 || rows <= 0 || cols <= 0 || passes <= 0) {
        return 0;
    }

    const int block = 8;
    const int cell_count = rows * cols;
    int updates = 0;

    for (int pass = 0; pass < passes; ++pass) {
        for (int bi = 0; bi < rows; bi += block) {
            int i_end = bi + block;
            if (i_end > rows) {
                i_end = rows;
            }

            for (int bj = 0; bj < cols; bj += block) {
                int j_end = bj + block;
                if (j_end > cols) {
                    j_end = cols;
                }

                for (int i = bi; i < i_end; ++i) {
                    int row_base = i * cols;
                    for (int j = bj; j < j_end; ++j) {
                        int idx = row_base + j;
                        int best = dist[idx];
                        int w = weights[idx];

                        if (i > 0) {
                            int from = dist[idx - cols];
                            if (from < inf && w <= inf - from) {
                                int cand = from + w;
                                if (cand < best) {
                                    best = cand;
                                }
                            }
                        }
                        if (i + 1 < rows) {
                            int from = dist[idx + cols];
                            if (from < inf && w <= inf - from) {
                                int cand = from + w;
                                if (cand < best) {
                                    best = cand;
                                }
                            }
                        }
                        if (j > 0) {
                            int from = dist[idx - 1];
                            if (from < inf && w <= inf - from) {
                                int cand = from + w;
                                if (cand < best) {
                                    best = cand;
                                }
                            }
                        }
                        if (j + 1 < cols) {
                            int from = dist[idx + 1];
                            if (from < inf && w <= inf - from) {
                                int cand = from + w;
                                if (cand < best) {
                                    best = cand;
                                }
                            }
                        }

                        if (best != dist[idx]) {
                            ++updates;
                        }
                        buffer[idx] = best;
                    }
                }
            }
        }

        for (int k = 0; k < cell_count; ++k) {
            dist[k] = buffer[k];
        }
    }

    return updates;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int relax_weighted_grid_blocked(const int *weights, int rows, int cols, int passes, int inf, int *dist, int *buffer)
{
    if (weights == 0 || dist == 0 || buffer == 0 || rows <= 0 || cols <= 0 || passes <= 0) {
        return 0;
    }

    const int cell_count = rows * cols;

    size_t vl = __riscv_vsetvlmax_e32m4();
    vuint32m4_t vid = __riscv_vid_v_u32m4(vl);
    vint32m4_t vzero = __riscv_vmv_v_x_i32m4(0, vl);
    vint32m4_t vinf = __riscv_vmv_v_x_i32m4((int32_t)inf, vl);
    vint32m4_t vupdates = vzero;

    for (int pass = 0; pass < passes; ++pass) {
        for (int i = 0; i < rows; ++i) {
            int row_base = i * cols;
            const int *dist_row = dist + row_base;
            const int *weights_row = weights + row_base;
            int *buffer_row = buffer + row_base;

            const int *dist_up = (i > 0) ? (dist_row - cols) : (const int *)0;
            const int *dist_down = (i + 1 < rows) ? (dist_row + cols) : (const int *)0;

            for (int j = 0; j < cols; j += (int)vl) {
                vuint32m4_t vcol = __riscv_vadd_vx_u32m4(vid, (uint32_t)j, vl);
                vbool8_t m_col = __riscv_vmsltu_vx_u32m4_b8(vcol, (uint32_t)cols, vl);

                vint32m4_t vdist0 = __riscv_vle32_v_i32m4_m(m_col, (const int32_t *)(dist_row + j), vl);
                vint32m4_t vbest = vdist0;
                vint32m4_t vw = __riscv_vle32_v_i32m4_m(m_col, (const int32_t *)(weights_row + j), vl);

                if (dist_up) {
                    vint32m4_t vfrom = __riscv_vle32_v_i32m4_m(m_col, (const int32_t *)(dist_up + j), vl);
                    vbool8_t m_from = __riscv_vmslt_vx_i32m4_b8(vfrom, (int32_t)inf, vl);
                    vint32m4_t vlimit = __riscv_vsub_vv_i32m4(vinf, vfrom, vl);
                    vbool8_t m_w_ok = __riscv_vmsle_vv_i32m4_b8(vw, vlimit, vl);
                    vbool8_t m_ok = __riscv_vmand_mm_b8(m_col, m_from, vl);
                    m_ok = __riscv_vmand_mm_b8(m_ok, m_w_ok, vl);
                    vint32m4_t vcand = __riscv_vadd_vv_i32m4(vfrom, vw, vl);
                    vbool8_t m_better = __riscv_vmslt_vv_i32m4_b8(vcand, vbest, vl);
                    m_better = __riscv_vmand_mm_b8(m_ok, m_better, vl);
                    vbest = __riscv_vmerge_vvm_i32m4(vbest, vcand, m_better, vl);
                }

                if (dist_down) {
                    vint32m4_t vfrom = __riscv_vle32_v_i32m4_m(m_col, (const int32_t *)(dist_down + j), vl);
                    vbool8_t m_from = __riscv_vmslt_vx_i32m4_b8(vfrom, (int32_t)inf, vl);
                    vint32m4_t vlimit = __riscv_vsub_vv_i32m4(vinf, vfrom, vl);
                    vbool8_t m_w_ok = __riscv_vmsle_vv_i32m4_b8(vw, vlimit, vl);
                    vbool8_t m_ok = __riscv_vmand_mm_b8(m_col, m_from, vl);
                    m_ok = __riscv_vmand_mm_b8(m_ok, m_w_ok, vl);
                    vint32m4_t vcand = __riscv_vadd_vv_i32m4(vfrom, vw, vl);
                    vbool8_t m_better = __riscv_vmslt_vv_i32m4_b8(vcand, vbest, vl);
                    m_better = __riscv_vmand_mm_b8(m_ok, m_better, vl);
                    vbest = __riscv_vmerge_vvm_i32m4(vbest, vcand, m_better, vl);
                }

                vbool8_t m_left = __riscv_vmsne_vx_u32m4_b8(vcol, 0, vl);
                m_left = __riscv_vmand_mm_b8(m_left, m_col, vl);
                vint32m4_t vfrom_left = __riscv_vle32_v_i32m4_m(m_left, (const int32_t *)(dist_row + j - 1), vl);
                vbool8_t m_from_left = __riscv_vmslt_vx_i32m4_b8(vfrom_left, (int32_t)inf, vl);
                vint32m4_t vlimit_left = __riscv_vsub_vv_i32m4(vinf, vfrom_left, vl);
                vbool8_t m_w_ok_left = __riscv_vmsle_vv_i32m4_b8(vw, vlimit_left, vl);
                vbool8_t m_ok_left = __riscv_vmand_mm_b8(m_left, m_from_left, vl);
                m_ok_left = __riscv_vmand_mm_b8(m_ok_left, m_w_ok_left, vl);
                vint32m4_t vcand_left = __riscv_vadd_vv_i32m4(vfrom_left, vw, vl);
                vbool8_t m_better_left = __riscv_vmslt_vv_i32m4_b8(vcand_left, vbest, vl);
                m_better_left = __riscv_vmand_mm_b8(m_ok_left, m_better_left, vl);
                vbest = __riscv_vmerge_vvm_i32m4(vbest, vcand_left, m_better_left, vl);

                vbool8_t m_right = __riscv_vmsltu_vx_u32m4_b8(vcol, (uint32_t)(cols - 1), vl);
                m_right = __riscv_vmand_mm_b8(m_right, m_col, vl);
                vint32m4_t vfrom_right = __riscv_vle32_v_i32m4_m(m_right, (const int32_t *)(dist_row + j + 1), vl);
                vbool8_t m_from_right = __riscv_vmslt_vx_i32m4_b8(vfrom_right, (int32_t)inf, vl);
                vint32m4_t vlimit_right = __riscv_vsub_vv_i32m4(vinf, vfrom_right, vl);
                vbool8_t m_w_ok_right = __riscv_vmsle_vv_i32m4_b8(vw, vlimit_right, vl);
                vbool8_t m_ok_right = __riscv_vmand_mm_b8(m_right, m_from_right, vl);
                m_ok_right = __riscv_vmand_mm_b8(m_ok_right, m_w_ok_right, vl);
                vint32m4_t vcand_right = __riscv_vadd_vv_i32m4(vfrom_right, vw, vl);
                vbool8_t m_better_right = __riscv_vmslt_vv_i32m4_b8(vcand_right, vbest, vl);
                m_better_right = __riscv_vmand_mm_b8(m_ok_right, m_better_right, vl);
                vbest = __riscv_vmerge_vvm_i32m4(vbest, vcand_right, m_better_right, vl);

                __riscv_vse32_v_i32m4_m(m_col, (int32_t *)(buffer_row + j), vbest, vl);

                vbool8_t m_changed = __riscv_vmslt_vv_i32m4_b8(vbest, vdist0, vl);
                vbool8_t m_upd = __riscv_vmand_mm_b8(m_col, m_changed, vl);
                vint32m4_t vinc = __riscv_vmerge_vxm_i32m4(vzero, 1, m_upd, vl);
                vupdates = __riscv_vadd_vv_i32m4(vupdates, vinc, vl);
            }
        }

        for (int k = 0; k < cell_count; k += (int)vl) {
            vuint32m4_t vind = __riscv_vadd_vx_u32m4(vid, (uint32_t)k, vl);
            vbool8_t m_in = __riscv_vmsltu_vx_u32m4_b8(vind, (uint32_t)cell_count, vl);
            vint32m4_t vbuf = __riscv_vle32_v_i32m4_m(m_in, (const int32_t *)(buffer + k), vl);
            __riscv_vse32_v_i32m4_m(m_in, (int32_t *)(dist + k), vbuf, vl);
        }
    }

    vint32m1_t vzero1 = __riscv_vmv_v_x_i32m1(0, 1);
    vint32m1_t vsum = __riscv_vredsum_vs_i32m4_i32m1(vupdates, vzero1, vl);
    return __riscv_vmv_x_s_i32m1_i32(vsum);
}
