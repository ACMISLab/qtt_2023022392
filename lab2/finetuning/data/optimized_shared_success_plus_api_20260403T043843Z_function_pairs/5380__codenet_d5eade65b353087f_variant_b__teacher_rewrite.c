/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5380
 * Dataset record id: teacher::codenet_d5eade65b353087f_variant_b::grounded_direct_v1
 * sample_id: codenet_d5eade65b353087f_variant_b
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
int block_neighborhood_score(const int *src, int rows, int cols, int src_stride,
                             int *dst, int dst_stride, int block_h, int block_w) {
    int r, c;

    if (!src || !dst || rows <= 0 || cols <= 0) {
        return -1;
    }
    if (src_stride < cols || dst_stride < cols) {
        return -1;
    }

    if (block_h <= 0) {
        block_h = 8;
    }
    if (block_w <= 0) {
        block_w = 8;
    }

    r = 0;
    while (r < rows) {
        c = 0;
        while (c < cols) {
            dst[r * dst_stride + c] = 0;
            c++;
        }
        r++;
    }

    if (rows < 3 || cols < 3) {
        return 0;
    }

    {
        int br = 1;
        while (br < rows - 1) {
            int r_end = br + block_h;
            if (r_end > rows - 1) {
                r_end = rows - 1;
            }

            int bc = 1;
            while (bc < cols - 1) {
                int c_end = bc + block_w;
                if (c_end > cols - 1) {
                    c_end = cols - 1;
                }

                r = br;
                while (r < r_end) {
                    const int *row_prev = src + (r - 1) * src_stride;
                    const int *row_cur = src + r * src_stride;
                    const int *row_next = src + (r + 1) * src_stride;

                    c = bc;
                    while (c < c_end) {
                        int sum9 = 0;
                        int center = row_cur[c];
                        int dx, dy;
                        int score, energy, magnitude, relax;

                        sum9 += row_prev[c - 1] + row_prev[c] + row_prev[c + 1];
                        sum9 += row_cur[c - 1] + row_cur[c] + row_cur[c + 1];
                        sum9 += row_next[c - 1] + row_next[c] + row_next[c + 1];

                        dx = row_cur[c + 1] - row_cur[c - 1];
                        dy = row_next[c] - row_prev[c];
                        score = sum9 - center * 9;
                        energy = dx * dx + dy * dy;
                        magnitude = (score < 0) ? -score : score;
                        relax = 0;

                        while ((((score > 0) && (energy == 0)) || (energy > magnitude)) && (relax < 3)) {
                            score = (score + dx + dy) / 2;
                            energy >>= 1;
                            magnitude = (score < 0) ? -score : score;
                            relax++;
                        }

                        dst[r * dst_stride + c] = score;
                        c++;
                    }

                    r++;
                }

                bc += block_w;
            }

            br += block_h;
        }
    }

    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int block_neighborhood_score(const int *src, int rows, int cols, int src_stride, int *dst, int dst_stride, int block_h, int block_w)
{
    int r, c;

    if (!src || !dst || rows <= 0 || cols <= 0) {
        return -1;
    }
    if (src_stride < cols || dst_stride < cols) {
        return -1;
    }

    if (block_h <= 0) {
        block_h = 8;
    }
    if (block_w <= 0) {
        block_w = 8;
    }

    r = 0;
    while (r < rows) {
        int *dst_row = dst + r * dst_stride;
        c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(dst_row + c, vzero, vl);
            c += (int)vl;
        }
        r++;
    }

    if (rows < 3 || cols < 3) {
        return 0;
    }

    {
        int br = 1;
        while (br < rows - 1) {
            int r_end = br + block_h;
            if (r_end > rows - 1) {
                r_end = rows - 1;
            }

            int bc = 1;
            while (bc < cols - 1) {
                int c_end = bc + block_w;
                if (c_end > cols - 1) {
                    c_end = cols - 1;
                }

                r = br;
                while (r < r_end) {
                    const int *row_prev = src + (r - 1) * src_stride;
                    const int *row_cur = src + r * src_stride;
                    const int *row_next = src + (r + 1) * src_stride;
                    int *dst_row = dst + r * dst_stride;

                    c = bc;
                    while (c < c_end) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(c_end - c));

                        vint32m1_t v_prev_l = __riscv_vle32_v_i32m1(row_prev + c - 1, vl);
                        vint32m1_t v_prev_c = __riscv_vle32_v_i32m1(row_prev + c, vl);
                        vint32m1_t v_prev_r = __riscv_vle32_v_i32m1(row_prev + c + 1, vl);

                        vint32m1_t v_cur_l = __riscv_vle32_v_i32m1(row_cur + c - 1, vl);
                        vint32m1_t v_cur_c = __riscv_vle32_v_i32m1(row_cur + c, vl);
                        vint32m1_t v_cur_r = __riscv_vle32_v_i32m1(row_cur + c + 1, vl);

                        vint32m1_t v_next_l = __riscv_vle32_v_i32m1(row_next + c - 1, vl);
                        vint32m1_t v_next_c = __riscv_vle32_v_i32m1(row_next + c, vl);
                        vint32m1_t v_next_r = __riscv_vle32_v_i32m1(row_next + c + 1, vl);

                        vint32m1_t v_sum9 = __riscv_vadd_vv_i32m1(v_prev_l, v_prev_c, vl);
                        v_sum9 = __riscv_vadd_vv_i32m1(v_sum9, v_prev_r, vl);
                        v_sum9 = __riscv_vadd_vv_i32m1(v_sum9, v_cur_l, vl);
                        v_sum9 = __riscv_vadd_vv_i32m1(v_sum9, v_cur_c, vl);
                        v_sum9 = __riscv_vadd_vv_i32m1(v_sum9, v_cur_r, vl);
                        v_sum9 = __riscv_vadd_vv_i32m1(v_sum9, v_next_l, vl);
                        v_sum9 = __riscv_vadd_vv_i32m1(v_sum9, v_next_c, vl);
                        v_sum9 = __riscv_vadd_vv_i32m1(v_sum9, v_next_r, vl);

                        vint32m1_t v_dx = __riscv_vsub_vv_i32m1(v_cur_r, v_cur_l, vl);
                        vint32m1_t v_dy = __riscv_vsub_vv_i32m1(v_next_c, v_prev_c, vl);
                        vint32m1_t v_score = __riscv_vsub_vv_i32m1(v_sum9, __riscv_vmul_vx_i32m1(v_cur_c, 9, vl), vl);

                        vint32m1_t v_energy = __riscv_vadd_vv_i32m1(__riscv_vmul_vv_i32m1(v_dx, v_dx, vl), __riscv_vmul_vv_i32m1(v_dy, v_dy, vl), vl);

                        vint32m1_t v_zero = __riscv_vmv_v_x_i32m1(0, vl);

                        vbool32_t m_score_neg = __riscv_vmslt_vx_i32m1_b32(v_score, 0, vl);
                        vint32m1_t v_score_neg = __riscv_vsub_vv_i32m1(v_zero, v_score, vl);
                        vint32m1_t v_mag = v_score;
                        v_mag = __riscv_vadd_vv_i32m1_m(m_score_neg, v_mag, __riscv_vsub_vv_i32m1(v_score_neg, v_score, vl), vl);

                        for (int relax = 0; relax < 3; ++relax) {
                            vbool32_t m_pos = __riscv_vmsgt_vx_i32m1_b32(v_score, 0, vl);
                            vbool32_t m_e0 = __riscv_vmseq_vx_i32m1_b32(v_energy, 0, vl);
                            vbool32_t m_a = __riscv_vmand_mm_b32(m_pos, m_e0, vl);
                            vbool32_t m_b = __riscv_vmsgt_vv_i32m1_b32(v_energy, v_mag, vl);
                            vbool32_t m_cond = __riscv_vmor_mm_b32(m_a, m_b, vl);

                            vint32m1_t v_s = __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(v_score, v_dx, vl), v_dy, vl);
                            vint32m1_t v_half = __riscv_vsra_vx_i32m1(v_s, 1, vl);
                            vint32m1_t v_corr = __riscv_vand_vv_i32m1(__riscv_vsra_vx_i32m1(v_s, 31, vl), __riscv_vand_vx_i32m1(v_s, 1, vl), vl);
                            vint32m1_t v_new_score = __riscv_vadd_vv_i32m1(v_half, v_corr, vl);

                            vint32m1_t v_diff_score = __riscv_vsub_vv_i32m1(v_new_score, v_score, vl);
                            v_score = __riscv_vadd_vv_i32m1_m(m_cond, v_score, v_diff_score, vl);

                            vint32m1_t v_new_energy = __riscv_vsra_vx_i32m1(v_energy, 1, vl);
                            vint32m1_t v_diff_energy = __riscv_vsub_vv_i32m1(v_new_energy, v_energy, vl);
                            v_energy = __riscv_vadd_vv_i32m1_m(m_cond, v_energy, v_diff_energy, vl);

                            m_score_neg = __riscv_vmslt_vx_i32m1_b32(v_score, 0, vl);
                            v_score_neg = __riscv_vsub_vv_i32m1(v_zero, v_score, vl);
                            v_mag = v_score;
                            v_mag = __riscv_vadd_vv_i32m1_m(m_score_neg, v_mag, __riscv_vsub_vv_i32m1(v_score_neg, v_score, vl), vl);
                        }

                        __riscv_vse32_v_i32m1(dst_row + c, v_score, vl);
                        c += (int)vl;
                    }

                    r++;
                }

                bc += block_w;
            }

            br += block_h;
        }
    }

    return 0;
}
