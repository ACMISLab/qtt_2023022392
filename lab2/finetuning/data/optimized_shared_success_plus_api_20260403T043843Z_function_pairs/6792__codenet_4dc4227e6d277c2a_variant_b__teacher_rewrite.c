/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6792
 * Dataset record id: teacher::codenet_4dc4227e6d277c2a_variant_b::grounded_direct_v1
 * sample_id: codenet_4dc4227e6d277c2a_variant_b
 * split: val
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
int build_tile_digit_prefix(const int *matrix, int rows, int cols,
                            int tile_h, int tile_w,
                            int place, int range,
                            int *prefix_out) {
    if (!matrix || !prefix_out || rows <= 0 || cols <= 0 ||
        tile_h <= 0 || tile_w <= 0 || place == 0 ||
        range <= 0 || range > 64) {
        return -1;
    }

    int tile_index = 0;

    for (int tr = 0; tr < rows; tr += tile_h) {
        int r_end = tr + tile_h;
        if (r_end > rows) r_end = rows;

        for (int tc = 0; tc < cols; tc += tile_w) {
            int c_end = tc + tile_w;
            if (c_end > cols) c_end = cols;

            int freq[64];
            for (int d = 0; d < range; ++d) {
                freq[d] = 0;
            }

            for (int r = tr; r < r_end; ++r) {
                const int *row_ptr = matrix + r * cols;
                for (int c = tc; c < c_end; ++c) {
                    int digit = (row_ptr[c] / place) % range;
                    if (digit < 0) digit += range;
                    freq[digit] += 1;
                }
            }

            int base = tile_index * range;
            int running = 0;
            for (int d = 0; d < range; ++d) {
                running += freq[d];
                prefix_out[base + d] = running;
            }

            tile_index++;
        }
    }

    return tile_index;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_tile_digit_prefix(const int *matrix, int rows, int cols, int tile_h, int tile_w, int place, int range, int *prefix_out)
{
    if (!matrix || !prefix_out || rows <= 0 || cols <= 0 ||
        tile_h <= 0 || tile_w <= 0 || place == 0 ||
        range <= 0 || range > 64) {
        return -1;
    }

    int tile_index = 0;

    for (int tr = 0; tr < rows; tr += tile_h) {
        int r_end = tr + tile_h;
        if (r_end > rows) r_end = rows;

        for (int tc = 0; tc < cols; tc += tile_w) {
            int c_end = tc + tile_w;
            if (c_end > cols) c_end = cols;

            int freq[64];
            for (int d = 0; d < range; ++d) {
                freq[d] = 0;
            }

            for (int r = tr; r < r_end; ++r) {
                const int *row_ptr = matrix + r * cols + tc;
                int width = c_end - tc;
                int c = 0;

                while (c < width) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(width - c));
                    vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(row_ptr + c), vl);

                    vint32m1_t q = __riscv_vdiv_vx_i32m1(v, place, vl);
                    vint32m1_t rem = __riscv_vrem_vx_i32m1(q, range, vl);
                    vint32m1_t rem_plus = __riscv_vadd_vx_i32m1(rem, range, vl);
                    vint32m1_t digit_i32 = __riscv_vrem_vx_i32m1(rem_plus, range, vl);

                    vuint32m1_t digit_u32 = __riscv_vreinterpret_v_i32m1_u32m1(digit_i32);
                    vuint32m1_t offsets = __riscv_vsll_vx_u32m1(digit_u32, 2, vl);

                    vuint32m1_t pending = offsets;
                    size_t pending_n = vl;
                    while (pending_n) {
                        size_t vlp = __riscv_vsetvl_e32m1(pending_n);
                        pending_n = vlp;

                        vuint32m1_t vid = __riscv_vid_v_u32m1(vlp);
                        vbool32_t mdup = __riscv_vmclr_m_b32(vlp);

                        for (size_t s = 1; s < vlp; ++s) {
                            vuint32m1_t zeros = __riscv_vmv_v_x_u32m1(0, vlp);
                            vuint32m1_t prev = __riscv_vslideup_vx_u32m1(zeros, pending, s, vlp);
                            vbool32_t meq = __riscv_vmseq_vv_u32m1_b32(pending, prev, vlp);
                            vbool32_t mge = __riscv_vmsgeu_vx_u32m1_b32(vid, (uint32_t)s, vlp);
                            vbool32_t md = __riscv_vmand_mm_b32(meq, mge, vlp);
                            mdup = __riscv_vmor_mm_b32(mdup, md, vlp);
                        }

                        vbool32_t mfirst = __riscv_vmnot_m_b32(mdup, vlp);
                        vint32m1_t cur = __riscv_vluxei32_v_i32m1((const int32_t *)freq, pending, vlp);
                        cur = __riscv_vadd_vx_i32m1(cur, 1, vlp);
                        __riscv_vsuxei32_v_i32m1_m(mfirst, (int32_t *)freq, pending, cur, vlp);

                        pending = __riscv_vcompress_vm_u32m1(pending, mdup, vlp);
                        pending_n = __riscv_vcpop_m_b32(mdup, vlp);
                    }

                    c += (int)vl;
                }
            }

            int base = tile_index * range;
            int running = 0;
            for (int d = 0; d < range; ++d) {
                running += freq[d];
                prefix_out[base + d] = running;
            }

            tile_index++;
        }
    }

    return tile_index;
}
