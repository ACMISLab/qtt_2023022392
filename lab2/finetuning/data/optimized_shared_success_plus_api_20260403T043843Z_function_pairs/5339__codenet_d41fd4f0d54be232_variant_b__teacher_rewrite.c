/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5339
 * Dataset record id: teacher::codenet_d41fd4f0d54be232_variant_b::grounded_direct_v1
 * sample_id: codenet_d41fd4f0d54be232_variant_b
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
int denoise_binary_grid(const unsigned char *grid, int rows, int cols, int stride, unsigned char *out, int out_stride) {
    int total_active = 0;
    if (rows <= 0 || cols <= 0) {
        return 0;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int active_neighbors = 0;

            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) {
                    continue;
                }

                const unsigned char *row_ptr = grid + rr * stride;
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c + dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    active_neighbors += (row_ptr[cc] != 0);
                }
            }

            {
                const unsigned char *src_row = grid + r * stride;
                unsigned char *dst_row = out + r * out_stride;
                unsigned char center = src_row[c];
                unsigned char next = 0;

                if (center) {
                    next = (unsigned char)(active_neighbors >= 4);
                } else {
                    next = (unsigned char)(active_neighbors >= 5);
                }

                dst_row[c] = next;
                total_active += (int)next;
            }
        }
    }

    return total_active;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int denoise_binary_grid(const unsigned char *grid, int rows, int cols, int stride, unsigned char *out, int out_stride)
{
    int total_active = 0;

    if (rows <= 0 || cols <= 0) {
        return 0;
    }

    if (rows < 3 || cols < 3) {
        for (int r = 0; r < rows; ++r) {
            const unsigned char *src_row = grid + r * stride;
            unsigned char *dst_row = out + r * out_stride;
            for (int c = 0; c < cols; ++c) {
                int active_neighbors = 0;
                for (int dr = -1; dr <= 1; ++dr) {
                    int rr = r + dr;
                    if (rr < 0 || rr >= rows) {
                        continue;
                    }
                    const unsigned char *row_ptr = grid + rr * stride;
                    for (int dc = -1; dc <= 1; ++dc) {
                        int cc = c + dc;
                        if (cc < 0 || cc >= cols) {
                            continue;
                        }
                        active_neighbors += (row_ptr[cc] != 0);
                    }
                }

                unsigned char center = src_row[c];
                unsigned char next = center ? (unsigned char)(active_neighbors >= 4) : (unsigned char)(active_neighbors >= 5);
                dst_row[c] = next;
                total_active += (int)next;
            }
        }
        return total_active;
    }

    const int interior = cols - 2;
    const size_t vl = __riscv_vsetvl_e8m1((size_t)interior);
    const int vec_end = (interior / (int)vl) * (int)vl;

    const vuint8m1_t vzero8 = __riscv_vmv_v_x_u8m1(0, vl);
    vuint32m4_t vacc_active = __riscv_vmv_v_x_u32m4(0, vl);

    for (int r = 0; r < rows; ++r) {
        const unsigned char *src_row = grid + r * stride;
        unsigned char *dst_row = out + r * out_stride;

        if (r == 0 || r == rows - 1) {
            for (int c = 0; c < cols; ++c) {
                int active_neighbors = 0;
                for (int dr = -1; dr <= 1; ++dr) {
                    int rr = r + dr;
                    if (rr < 0 || rr >= rows) {
                        continue;
                    }
                    const unsigned char *row_ptr = grid + rr * stride;
                    for (int dc = -1; dc <= 1; ++dc) {
                        int cc = c + dc;
                        if (cc < 0 || cc >= cols) {
                            continue;
                        }
                        active_neighbors += (row_ptr[cc] != 0);
                    }
                }

                unsigned char center = src_row[c];
                unsigned char next =
                    center ? (unsigned char)(active_neighbors >= 4) : (unsigned char)(active_neighbors >= 5);
                dst_row[c] = next;
                total_active += (int)next;
            }
            continue;
        }

        for (int edge = 0; edge < 2; ++edge) {
            int c = (edge == 0) ? 0 : (cols - 1);
            int active_neighbors = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) {
                    continue;
                }
                const unsigned char *row_ptr = grid + rr * stride;
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c + dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    active_neighbors += (row_ptr[cc] != 0);
                }
            }

            unsigned char center = src_row[c];
            unsigned char next = center ? (unsigned char)(active_neighbors >= 4) : (unsigned char)(active_neighbors >= 5);
            dst_row[c] = next;
            total_active += (int)next;
        }

        const unsigned char *row_above = src_row - stride;
        const unsigned char *row_below = src_row + stride;

        for (int x = 0; x < vec_end; x += (int)vl) {
            const int c = 1 + x;

            const vuint8m1_t tl = __riscv_vle8_v_u8m1(row_above + c - 1, vl);
            const vuint8m1_t tm = __riscv_vle8_v_u8m1(row_above + c, vl);
            const vuint8m1_t tr = __riscv_vle8_v_u8m1(row_above + c + 1, vl);

            const vuint8m1_t ml = __riscv_vle8_v_u8m1(src_row + c - 1, vl);
            const vuint8m1_t mm = __riscv_vle8_v_u8m1(src_row + c, vl);
            const vuint8m1_t mr = __riscv_vle8_v_u8m1(src_row + c + 1, vl);

            const vuint8m1_t bl = __riscv_vle8_v_u8m1(row_below + c - 1, vl);
            const vuint8m1_t bm = __riscv_vle8_v_u8m1(row_below + c, vl);
            const vuint8m1_t br = __riscv_vle8_v_u8m1(row_below + c + 1, vl);

            const vbool8_t m_tl = __riscv_vmsne_vx_u8m1_b8(tl, 0, vl);
            const vbool8_t m_tm = __riscv_vmsne_vx_u8m1_b8(tm, 0, vl);
            const vbool8_t m_tr = __riscv_vmsne_vx_u8m1_b8(tr, 0, vl);
            const vbool8_t m_ml = __riscv_vmsne_vx_u8m1_b8(ml, 0, vl);
            const vbool8_t m_mm = __riscv_vmsne_vx_u8m1_b8(mm, 0, vl);
            const vbool8_t m_mr = __riscv_vmsne_vx_u8m1_b8(mr, 0, vl);
            const vbool8_t m_bl = __riscv_vmsne_vx_u8m1_b8(bl, 0, vl);
            const vbool8_t m_bm = __riscv_vmsne_vx_u8m1_b8(bm, 0, vl);
            const vbool8_t m_br = __riscv_vmsne_vx_u8m1_b8(br, 0, vl);

            const vuint8m1_t b_tl = __riscv_vmerge_vxm_u8m1(vzero8, 1, m_tl, vl);
            const vuint8m1_t b_tm = __riscv_vmerge_vxm_u8m1(vzero8, 1, m_tm, vl);
            const vuint8m1_t b_tr = __riscv_vmerge_vxm_u8m1(vzero8, 1, m_tr, vl);
            const vuint8m1_t b_ml = __riscv_vmerge_vxm_u8m1(vzero8, 1, m_ml, vl);
            const vuint8m1_t b_mm = __riscv_vmerge_vxm_u8m1(vzero8, 1, m_mm, vl);
            const vuint8m1_t b_mr = __riscv_vmerge_vxm_u8m1(vzero8, 1, m_mr, vl);
            const vuint8m1_t b_bl = __riscv_vmerge_vxm_u8m1(vzero8, 1, m_bl, vl);
            const vuint8m1_t b_bm = __riscv_vmerge_vxm_u8m1(vzero8, 1, m_bm, vl);
            const vuint8m1_t b_br = __riscv_vmerge_vxm_u8m1(vzero8, 1, m_br, vl);

            vuint8m1_t top = __riscv_vadd_vv_u8m1(b_tl, b_tm, vl);
            top = __riscv_vadd_vv_u8m1(top, b_tr, vl);
            vuint8m1_t mid = __riscv_vadd_vv_u8m1(b_ml, b_mm, vl);
            mid = __riscv_vadd_vv_u8m1(mid, b_mr, vl);
            vuint8m1_t bot = __riscv_vadd_vv_u8m1(b_bl, b_bm, vl);
            bot = __riscv_vadd_vv_u8m1(bot, b_br, vl);

            vuint8m1_t sum = __riscv_vadd_vv_u8m1(top, mid, vl);
            sum = __riscv_vadd_vv_u8m1(sum, bot, vl);

            const vbool8_t m_ge5 = __riscv_vmsgeu_vx_u8m1_b8(sum, 5, vl);
            const vbool8_t m_eq4 = __riscv_vmseq_vx_u8m1_b8(sum, 4, vl);
            const vbool8_t m_eq4_center = __riscv_vmand_mm_b8(m_eq4, m_mm, vl);
            const vbool8_t m_next = __riscv_vmor_mm_b8(m_ge5, m_eq4_center, vl);

            const vuint8m1_t next = __riscv_vmerge_vxm_u8m1(vzero8, 1, m_next, vl);
            __riscv_vse8_v_u8m1(dst_row + c, next, vl);

            const vuint16m2_t next16 = __riscv_vwaddu_vx_u16m2(next, 0, vl);
            const vuint32m4_t next32 = __riscv_vwaddu_vx_u32m4(next16, 0, vl);
            vacc_active = __riscv_vadd_vv_u32m4(vacc_active, next32, vl);
        }

        for (int c = 1 + vec_end; c < cols - 1; ++c) {
            const int active_neighbors = (row_above[c - 1] != 0) + (row_above[c] != 0) + (row_above[c + 1] != 0) +
                                         (src_row[c - 1] != 0) + (src_row[c] != 0) + (src_row[c + 1] != 0) +
                                         (row_below[c - 1] != 0) + (row_below[c] != 0) + (row_below[c + 1] != 0);
            const unsigned char center = src_row[c];
            const unsigned char next =
                center ? (unsigned char)(active_neighbors >= 4) : (unsigned char)(active_neighbors >= 5);
            dst_row[c] = next;
            total_active += (int)next;
        }
    }

    const vuint32m1_t vzero32 = __riscv_vmv_v_x_u32m1(0, vl);
    const vuint32m1_t vred = __riscv_vredsum_vs_u32m4_u32m1(vacc_active, vzero32, vl);
    total_active += (int)__riscv_vmv_x_s_u32m1_u32(vred);

    return total_active;
}
