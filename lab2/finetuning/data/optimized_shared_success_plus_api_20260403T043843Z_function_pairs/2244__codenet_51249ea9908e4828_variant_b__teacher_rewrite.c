/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2244
 * Dataset record id: teacher::codenet_51249ea9908e4828_variant_b::grounded_direct_v1
 * sample_id: codenet_51249ea9908e4828_variant_b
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
void diffuse_jagged_grid(const int *src, int *dst, const int *row_span, int rows, int cols, int stride)
{
    int phase = 3;
    for (int block_row = 0; block_row < rows; block_row += 4) {
        int block_end = block_row + 4;
        if (block_end > rows) {
            block_end = rows;
        }

        for (int r = block_row; r < block_end; ++r) {
            int span = row_span[r];
            if (span < 0) {
                span = 0;
            } else if (span > cols) {
                span = cols;
            }

            for (int c = 0; c < span; ++c) {
                int acc = 0;
                int n = 0;
                int r0 = (r > 0) ? (r - 1) : r;
                int r1 = (r + 1 < rows) ? (r + 1) : r;

                for (int rr = r0; rr <= r1; ++rr) {
                    int rr_span = row_span[rr];
                    if (rr_span < 0) {
                        rr_span = 0;
                    } else if (rr_span > cols) {
                        rr_span = cols;
                    }

                    int c0 = (c > 0) ? (c - 1) : c;
                    int c1 = (c + 1 < rr_span) ? (c + 1) : (rr_span - 1);

                    for (int cc = c0; cc <= c1; ++cc) {
                        acc += src[rr * stride + cc];
                        ++n;
                    }
                }

                dst[r * stride + c] = acc / (n > 0 ? n : 1) + ((phase + r + c * 2) % 9);
            }

            for (int c = span; c < cols; ++c) {
                dst[r * stride + c] = 0;
            }
        }

        phase += 5;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void diffuse_jagged_grid(const int *src, int *dst, const int *row_span, int rows, int cols, int stride)
{
    int phase = 3;
    for (int block_row = 0; block_row < rows; block_row += 4) {
        int block_end = block_row + 4;
        if (block_end > rows) {
            block_end = rows;
        }

        for (int r = block_row; r < block_end; ++r) {
            int span = row_span[r];
            if (span < 0) {
                span = 0;
            } else if (span > cols) {
                span = cols;
            }

            int r0 = (r > 0) ? (r - 1) : r;
            int r1 = (r + 1 < rows) ? (r + 1) : r;

            int c = 0;
            while (c < span) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(span - c));

                vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
                vuint32m1_t vcol = __riscv_vadd_vx_u32m1(vid, (uint32_t)c, vl);

                vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vl);
                vint32m1_t vcnt = __riscv_vmv_v_x_i32m1(0, vl);

                for (int rr = r0; rr <= r1; ++rr) {
                    int rr_span = row_span[rr];
                    if (rr_span < 0) {
                        rr_span = 0;
                    } else if (rr_span > cols) {
                        rr_span = cols;
                    }

                    const int *rowp = src + rr * stride + c;
                    vint32m1_t v_center = __riscv_vle32_v_i32m1((const int32_t *)rowp, vl);

                    int left_halo = 0;
                    if (c > 0 && c <= rr_span) {
                        left_halo = src[rr * stride + c - 1];
                    }
                    int c_next = c + (int)vl;
                    int right_halo = 0;
                    if (c_next < rr_span) {
                        right_halo = src[rr * stride + c_next];
                    }

                    vint32m1_t v_left = __riscv_vslide1up_vx_i32m1(v_center, left_halo, vl);
                    vint32m1_t v_right = __riscv_vslide1down_vx_i32m1(v_center, right_halo, vl);

                    vbool32_t m_center = __riscv_vmsltu_vx_u32m1_b32(vcol, (uint32_t)rr_span, vl);
                    vbool32_t m_left = __riscv_vmand_mm_b32(__riscv_vmsne_vx_u32m1_b32(vcol, 0u, vl),
                                                            __riscv_vmsleu_vx_u32m1_b32(vcol, (uint32_t)rr_span, vl),
                                                            vl);
                    vbool32_t m_right = (rr_span > 1)
                                            ? __riscv_vmsltu_vx_u32m1_b32(vcol, (uint32_t)(rr_span - 1), vl)
                                            : __riscv_vmclr_m_b32(vl);

                    vsum = __riscv_vadd_vv_i32m1_m(m_center, vsum, v_center, vl);
                    vcnt = __riscv_vadd_vx_i32m1_m(m_center, vcnt, 1, vl);

                    vsum = __riscv_vadd_vv_i32m1_m(m_left, vsum, v_left, vl);
                    vcnt = __riscv_vadd_vx_i32m1_m(m_left, vcnt, 1, vl);

                    vsum = __riscv_vadd_vv_i32m1_m(m_right, vsum, v_right, vl);
                    vcnt = __riscv_vadd_vx_i32m1_m(m_right, vcnt, 1, vl);
                }

                vint32m1_t vavg = __riscv_vdiv_vv_i32m1(vsum, vcnt, vl);

                int base = phase + r;
                vint32m1_t vcol_i = __riscv_vreinterpret_v_u32m1_i32m1(vcol);
                vint32m1_t vterm = __riscv_vsll_vx_i32m1(vcol_i, 1, vl);
                vterm = __riscv_vadd_vx_i32m1(vterm, base, vl);
                vterm = __riscv_vrem_vx_i32m1(vterm, 9, vl);

                vint32m1_t vout = __riscv_vadd_vv_i32m1(vavg, vterm, vl);
                __riscv_vse32_v_i32m1((int32_t *)(dst + r * stride + c), vout, vl);
                c += (int)vl;
            }

            while (c < cols) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
                vint32m1_t zeros = __riscv_vmv_v_x_i32m1(0, vl);
                __riscv_vse32_v_i32m1((int32_t *)(dst + r * stride + c), zeros, vl);
                c += (int)vl;
            }
        }

        phase += 5;
    }
}
