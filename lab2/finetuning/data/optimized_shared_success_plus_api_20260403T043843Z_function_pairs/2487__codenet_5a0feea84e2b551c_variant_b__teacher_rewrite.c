/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2487
 * Dataset record id: teacher::codenet_5a0feea84e2b551c_variant_b::grounded_direct_v1
 * sample_id: codenet_5a0feea84e2b551c_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
void tiled_box_filter_3x3(const float *src, float *dst, int rows, int cols, int src_stride, int dst_stride, int tile_h, int tile_w) {
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0 || src_stride < cols || dst_stride < cols) {
        return;
    }

    if (tile_h <= 0) {
        tile_h = 16;
    }
    if (tile_w <= 0) {
        tile_w = 16;
    }

    for (int c = 0; c < cols; ++c) {
        dst[c] = src[c];
    }

    if (rows > 1) {
        int last_row_src = (rows - 1) * src_stride;
        int last_row_dst = (rows - 1) * dst_stride;
        for (int c = 0; c < cols; ++c) {
            dst[last_row_dst + c] = src[last_row_src + c];
        }
    }

    for (int r = 1; r < rows - 1; ++r) {
        int src_base = r * src_stride;
        int dst_base = r * dst_stride;
        dst[dst_base] = src[src_base];
        if (cols > 1) {
            dst[dst_base + cols - 1] = src[src_base + cols - 1];
        }
    }

    if (rows < 3 || cols < 3) {
        return;
    }

    for (int br = 1; br < rows - 1; br += tile_h) {
        int r_end = br + tile_h;
        if (r_end > rows - 1) {
            r_end = rows - 1;
        }

        for (int bc = 1; bc < cols - 1; bc += tile_w) {
            int c_end = bc + tile_w;
            if (c_end > cols - 1) {
                c_end = cols - 1;
            }

            for (int r = br; r < r_end; ++r) {
                const float *up = src + (r - 1) * src_stride;
                const float *mid = src + r * src_stride;
                const float *down = src + (r + 1) * src_stride;
                float *out = dst + r * dst_stride;

                for (int c = bc; c < c_end; ++c) {
                    float sum = up[c - 1] + up[c] + up[c + 1]
                              + mid[c - 1] + mid[c] + mid[c + 1]
                              + down[c - 1] + down[c] + down[c + 1];
                    out[c] = sum * 0.1111111111f;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void tiled_box_filter_3x3(const float *src, float *dst, int rows, int cols, int src_stride, int dst_stride, int tile_h, int tile_w)
{
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0 || src_stride < cols || dst_stride < cols) {
        return;
    }

    if (tile_h <= 0) {
        tile_h = 16;
    }
    if (tile_w <= 0) {
        tile_w = 16;
    }

    const float scale = 0.1111111111f;

    for (int c = 0; c < cols; ++c) {
        dst[c] = src[c];
    }

    if (rows > 1) {
        int last_row_src = (rows - 1) * src_stride;
        int last_row_dst = (rows - 1) * dst_stride;
        for (int c = 0; c < cols; ++c) {
            dst[last_row_dst + c] = src[last_row_src + c];
        }
    }

    for (int r = 1; r < rows - 1; ++r) {
        int src_base = r * src_stride;
        int dst_base = r * dst_stride;
        dst[dst_base] = src[src_base];
        if (cols > 1) {
            dst[dst_base + cols - 1] = src[src_base + cols - 1];
        }
    }

    if (rows < 3 || cols < 3) {
        return;
    }

    for (int br = 1; br < rows - 1; br += tile_h) {
        int r_end = br + tile_h;
        if (r_end > rows - 1) {
            r_end = rows - 1;
        }

        for (int bc = 1; bc < cols - 1; bc += tile_w) {
            int c_end = bc + tile_w;
            if (c_end > cols - 1) {
                c_end = cols - 1;
            }

            for (int r = br; r < r_end; ++r) {
                const float *up = src + (r - 1) * src_stride;
                const float *mid = src + r * src_stride;
                const float *down = src + (r + 1) * src_stride;
                float *out = dst + r * dst_stride;

                int c = bc;
                while (c < c_end) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(c_end - c));

                    vfloat32m1_t sum = __riscv_vle32_v_f32m1(up + c - 1, vl);
                    sum = __riscv_vfadd_vv_f32m1(sum, __riscv_vle32_v_f32m1(up + c, vl), vl);
                    sum = __riscv_vfadd_vv_f32m1(sum, __riscv_vle32_v_f32m1(up + c + 1, vl), vl);
                    sum = __riscv_vfadd_vv_f32m1(sum, __riscv_vle32_v_f32m1(mid + c - 1, vl), vl);
                    sum = __riscv_vfadd_vv_f32m1(sum, __riscv_vle32_v_f32m1(mid + c, vl), vl);
                    sum = __riscv_vfadd_vv_f32m1(sum, __riscv_vle32_v_f32m1(mid + c + 1, vl), vl);
                    sum = __riscv_vfadd_vv_f32m1(sum, __riscv_vle32_v_f32m1(down + c - 1, vl), vl);
                    sum = __riscv_vfadd_vv_f32m1(sum, __riscv_vle32_v_f32m1(down + c, vl), vl);
                    sum = __riscv_vfadd_vv_f32m1(sum, __riscv_vle32_v_f32m1(down + c + 1, vl), vl);

                    sum = __riscv_vfmul_vf_f32m1(sum, scale, vl);
                    __riscv_vse32_v_f32m1(out + c, sum, vl);

                    c += (int)vl;
                }
            }
        }
    }
}
