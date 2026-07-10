/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3016
 * Dataset record id: teacher::codenet_6fcb5c29c999e05c_variant_b::grounded_direct_v1
 * sample_id: codenet_6fcb5c29c999e05c_variant_b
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
int tiled_neighborhood_score(const int *src, int *dst, int rows, int cols, int tile_h, int tile_w, int target)
{
    if (src == 0 || dst == 0 || rows < 3 || cols < 3 || tile_h <= 0 || tile_w <= 0) {
        return 0;
    }

    int hits = 0;

    for (int r0 = 1; r0 < rows - 1; r0 += tile_h) {
        int r1 = r0 + tile_h;
        if (r1 > rows - 1) {
            r1 = rows - 1;
        }

        for (int c0 = 1; c0 < cols - 1; c0 += tile_w) {
            int c1 = c0 + tile_w;
            if (c1 > cols - 1) {
                c1 = cols - 1;
            }

            for (int r = r0; r < r1; ++r) {
                for (int c = c0; c < c1; ++c) {
                    int center = src[r * cols + c];
                    int north = src[(r - 1) * cols + c];
                    int south = src[(r + 1) * cols + c];
                    int west = src[r * cols + (c - 1)];
                    int east = src[r * cols + (c + 1)];

                    int corner_sum =
                        src[(r - 1) * cols + (c - 1)] +
                        src[(r - 1) * cols + (c + 1)] +
                        src[(r + 1) * cols + (c - 1)] +
                        src[(r + 1) * cols + (c + 1)];

                    int cross_sum = north + south + west + east;
                    dst[r * cols + c] = center + cross_sum - (corner_sum >> 1);

                    if (north + south + west + east + r + c == target) {
                        ++hits;
                    }
                }
            }
        }
    }

    for (int c = 0; c < cols; ++c) {
        dst[c] = src[c];
        dst[(rows - 1) * cols + c] = src[(rows - 1) * cols + c];
    }

    for (int r = 1; r < rows - 1; ++r) {
        dst[r * cols] = src[r * cols];
        dst[r * cols + (cols - 1)] = src[r * cols + (cols - 1)];
    }

    return hits;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int tiled_neighborhood_score(const int *src, int *dst, int rows, int cols, int tile_h, int tile_w, int target)
{
    if (src == 0 || dst == 0 || rows < 3 || cols < 3 || tile_h <= 0 || tile_w <= 0) {
        return 0;
    }

    const size_t vlmax = __riscv_vsetvlmax_e32m1();
    vuint32m1_t hit_acc = __riscv_vmv_v_x_u32m1(0, vlmax);

    for (int r0 = 1; r0 < rows - 1; r0 += tile_h) {
        int r1 = r0 + tile_h;
        if (r1 > rows - 1) {
            r1 = rows - 1;
        }

        for (int c0 = 1; c0 < cols - 1; c0 += tile_w) {
            int c1 = c0 + tile_w;
            if (c1 > cols - 1) {
                c1 = cols - 1;
            }

            for (int r = r0; r < r1; ++r) {
                const int *row_n = src + (r - 1) * cols;
                const int *row_c = src + r * cols;
                const int *row_s = src + (r + 1) * cols;
                int *row_d = dst + r * cols;

                int c = c0;
                while (c < c1) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(c1 - c));

                    vint32m1_t v_center = __riscv_vle32_v_i32m1(row_c + c, vl);
                    vint32m1_t v_north = __riscv_vle32_v_i32m1(row_n + c, vl);
                    vint32m1_t v_south = __riscv_vle32_v_i32m1(row_s + c, vl);
                    vint32m1_t v_west = __riscv_vle32_v_i32m1(row_c + c - 1, vl);
                    vint32m1_t v_east = __riscv_vle32_v_i32m1(row_c + c + 1, vl);

                    vint32m1_t v_cross = __riscv_vadd_vv_i32m1(v_north, v_south, vl);
                    v_cross = __riscv_vadd_vv_i32m1(v_cross, v_west, vl);
                    v_cross = __riscv_vadd_vv_i32m1(v_cross, v_east, vl);

                    vint32m1_t v_nw = __riscv_vle32_v_i32m1(row_n + c - 1, vl);
                    vint32m1_t v_ne = __riscv_vle32_v_i32m1(row_n + c + 1, vl);
                    vint32m1_t v_sw = __riscv_vle32_v_i32m1(row_s + c - 1, vl);
                    vint32m1_t v_se = __riscv_vle32_v_i32m1(row_s + c + 1, vl);

                    vint32m1_t v_corner = __riscv_vadd_vv_i32m1(v_nw, v_ne, vl);
                    v_corner = __riscv_vadd_vv_i32m1(v_corner, v_sw, vl);
                    v_corner = __riscv_vadd_vv_i32m1(v_corner, v_se, vl);
                    vint32m1_t v_corner_half = __riscv_vsra_vx_i32m1(v_corner, 1, vl);

                    vint32m1_t v_out = __riscv_vadd_vv_i32m1(v_center, v_cross, vl);
                    v_out = __riscv_vsub_vv_i32m1(v_out, v_corner_half, vl);
                    __riscv_vse32_v_i32m1(row_d + c, v_out, vl);

                    vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
                    vuint32m1_t vc_u = __riscv_vadd_vx_u32m1(vid, (unsigned int)c, vl);
                    vint32m1_t vc_i = __riscv_vreinterpret_v_u32m1_i32m1(vc_u);
                    vint32m1_t v_rc = __riscv_vadd_vx_i32m1(vc_i, r, vl);

                    vint32m1_t v_hit_sum = __riscv_vadd_vv_i32m1(v_cross, v_rc, vl);
                    vbool32_t mask_hit = __riscv_vmseq_vx_i32m1_b32(v_hit_sum, target, vl);
                    vuint32m1_t zero = __riscv_vmv_v_x_u32m1(0, vl);
                    vuint32m1_t inc = __riscv_vmerge_vxm_u32m1(zero, 1u, mask_hit, vl);
                    hit_acc = __riscv_vadd_vv_u32m1(hit_acc, inc, vl);

                    c += (int)vl;
                }
            }
        }
    }

    for (int c = 0; c < cols; ++c) {
        dst[c] = src[c];
        dst[(rows - 1) * cols + c] = src[(rows - 1) * cols + c];
    }

    for (int r = 1; r < rows - 1; ++r) {
        dst[r * cols] = src[r * cols];
        dst[r * cols + (cols - 1)] = src[r * cols + (cols - 1)];
    }

    vuint32m1_t red = __riscv_vredsum_vs_u32m1_u32m1(hit_acc, __riscv_vmv_v_x_u32m1(0, vlmax), vlmax);
    return (int)__riscv_vmv_x_s_u32m1_u32(red);
}
