/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4407
 * Dataset record id: teacher::codenet_aa3a0dbb2dfe1a45_variant_b::grounded_direct_v1
 * sample_id: codenet_aa3a0dbb2dfe1a45_variant_b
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
void build_density_map(const int *grid, int *density, int rows, int cols, int base_radius)
{
    if (!grid || !density || rows <= 0 || cols <= 0) {
        return;
    }
    if (base_radius < 1) {
        base_radius = 1;
    }

    for (int r = 0; r < rows; ++r) {
        int row_off = r * cols;
        for (int c = 0; c < cols; ++c) {
            density[row_off + c] = 0;
        }
    }

    for (int block_r = 0; block_r < rows; block_r += 4) {
        int block_r_end = block_r + 4;
        if (block_r_end > rows) {
            block_r_end = rows;
        }

        for (int block_c = 0; block_c < cols; block_c += 4) {
            int block_c_end = block_c + 4;
            if (block_c_end > cols) {
                block_c_end = cols;
            }

            for (int r = block_r; r < block_r_end; ++r) {
                int src_row = r * cols;
                for (int c = block_c; c < block_c_end; ++c) {
                    int idx = src_row + c;
                    int boat = grid[idx];
                    if (boat <= 0) {
                        continue;
                    }

                    int reach = base_radius + (boat > 4 ? 4 : boat);
                    int top = r - reach;
                    int bottom = r + reach;
                    int left = c - reach;
                    int right = c + reach;

                    if (top < 0) top = 0;
                    if (left < 0) left = 0;
                    if (bottom >= rows) bottom = rows - 1;
                    if (right >= cols) right = cols - 1;

                    for (int a = top; a <= bottom; ++a) {
                        int dr = (a > r) ? (a - r) : (r - a);
                        int dst_row = a * cols;
                        for (int b = left; b <= right; ++b) {
                            int dc = (b > c) ? (b - c) : (c - b);
                            int shell = (dr > dc) ? dr : dc;
                            int add = boat - shell;
                            if (add > 0) {
                                density[dst_row + b] += add;
                            }
                        }
                    }

                    density[idx] -= boat;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void build_density_map(const int *grid, int *density, int rows, int cols, int base_radius)
{
    if (!grid || !density || rows <= 0 || cols <= 0) {
        return;
    }
    if (base_radius < 1) {
        base_radius = 1;
    }

    for (int r = 0; r < rows; ++r) {
        int *dst = density + r * cols;
        int rem = cols;
        while (rem > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)rem);
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1((int32_t *)dst, vz, vl);
            dst += (int)vl;
            rem -= (int)vl;
        }
    }

    for (int block_r = 0; block_r < rows; block_r += 4) {
        int block_r_end = block_r + 4;
        if (block_r_end > rows) {
            block_r_end = rows;
        }

        for (int block_c = 0; block_c < cols; block_c += 4) {
            int block_c_end = block_c + 4;
            if (block_c_end > cols) {
                block_c_end = cols;
            }

            for (int r = block_r; r < block_r_end; ++r) {
                int src_row = r * cols;
                for (int c = block_c; c < block_c_end; ++c) {
                    int idx = src_row + c;
                    int boat = grid[idx];
                    if (boat <= 0) {
                        continue;
                    }

                    int reach = base_radius + (boat > 4 ? 4 : boat);
                    int top = r - reach;
                    int bottom = r + reach;
                    int left = c - reach;
                    int right = c + reach;

                    if (top < 0) top = 0;
                    if (left < 0) left = 0;
                    if (bottom >= rows) bottom = rows - 1;
                    if (right >= cols) right = cols - 1;

                    for (int a = top; a <= bottom; ++a) {
                        int dr = (a > r) ? (a - r) : (r - a);
                        int *dst_row_ptr = density + a * cols;

                        int b = left;
                        int span = right - left + 1;
                        while (span > 0) {
                            size_t vl = __riscv_vsetvl_e32m1((size_t)span);

                            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                            vuint32m1_t vid_u = __riscv_vid_v_u32m1(vl);
                            vint32m1_t vid = __riscv_vreinterpret_v_u32m1_i32m1(vid_u);
                            vint32m1_t vind = __riscv_vadd_vx_i32m1(vid, b, vl);

                            vint32m1_t vdiff = __riscv_vsub_vx_i32m1(vind, c, vl);
                            vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vdiff, 0, vl);
                            vint32m1_t vneg = __riscv_vsub_vv_i32m1(vzero, vdiff, vl);
                            vint32m1_t vdc = __riscv_vmerge_vvm_i32m1(vdiff, vneg, mneg, vl);

                            vint32m1_t vdr = __riscv_vmv_v_x_i32m1(dr, vl);
                            vbool32_t mdgt = __riscv_vmsgt_vx_i32m1_b32(vdc, dr, vl);
                            vint32m1_t vshell = __riscv_vmerge_vvm_i32m1(vdr, vdc, mdgt, vl);

                            vint32m1_t vboat = __riscv_vmv_v_x_i32m1(boat, vl);
                            vint32m1_t vadd = __riscv_vsub_vv_i32m1(vboat, vshell, vl);
                            vbool32_t mpos = __riscv_vmsgt_vx_i32m1_b32(vadd, 0, vl);
                            vint32m1_t vdelta = __riscv_vmerge_vvm_i32m1(vzero, vadd, mpos, vl);

                            vint32m1_t vdst = __riscv_vle32_v_i32m1((const int32_t *)(dst_row_ptr + b), vl);
                            vint32m1_t vsum = __riscv_vadd_vv_i32m1(vdst, vdelta, vl);
                            __riscv_vse32_v_i32m1((int32_t *)(dst_row_ptr + b), vsum, vl);

                            b += (int)vl;
                            span -= (int)vl;
                        }
                    }

                    density[idx] -= boat;
                }
            }
        }
    }
}
