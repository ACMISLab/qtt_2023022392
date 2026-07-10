/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6580
 * Dataset record id: teacher::codenet_1770e2cf50cab48d_variant_b::typed_lane_retry_v1
 * sample_id: codenet_1770e2cf50cab48d_variant_b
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
void smooth_matrix_blocked(const float *src, float *dst, int rows, int cols, int src_stride, int dst_stride, int block_size) {
    if (rows <= 0 || cols <= 0 || src_stride < cols || dst_stride < cols) {
        return;
    }
    if (block_size <= 0) {
        block_size = 16;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            dst[r * dst_stride + c] = 0.0f;
        }
    }

    for (int br = 1; br < rows - 1; br += block_size) {
        int r_end = br + block_size;
        if (r_end > rows - 1) {
            r_end = rows - 1;
        }

        for (int bc = 1; bc < cols - 1; bc += block_size) {
            int c_end = bc + block_size;
            if (c_end > cols - 1) {
                c_end = cols - 1;
            }

            for (int r = br; r < r_end; ++r) {
                const float *up = src + (r - 1) * src_stride;
                const float *mid = src + r * src_stride;
                const float *down = src + (r + 1) * src_stride;
                float *out = dst + r * dst_stride;

                for (int c = bc; c < c_end; ++c) {
                    float sum =
                        up[c - 1] + up[c] + up[c + 1] +
                        mid[c - 1] + mid[c] + mid[c + 1] +
                        down[c - 1] + down[c] + down[c + 1];
                    out[c] = sum * (1.0f / 9.0f);
                }
            }
        }
    }

    for (int r = 0; r < rows; ++r) {
        dst[r * dst_stride] = src[r * src_stride];
        if (cols > 1) {
            dst[r * dst_stride + (cols - 1)] = src[r * src_stride + (cols - 1)];
        }
    }

    for (int c = 0; c < cols; ++c) {
        dst[c] = src[c];
        if (rows > 1) {
            dst[(rows - 1) * dst_stride + c] = src[(rows - 1) * src_stride + c];
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void smooth_matrix_blocked(const float *src, float *dst, int rows, int cols, int src_stride, int dst_stride, int block_size)
{
    if (rows <= 0 || cols <= 0 || src_stride < cols || dst_stride < cols) {
        return;
    }
    if (block_size <= 0) {
        block_size = 16;
    }
    const float inv9 = 1.0f / 9.0f;

    for (int br = 1; br < rows - 1; br += block_size) {
        int r_end = br + block_size;
        if (r_end > rows - 1) {
            r_end = rows - 1;
        }

        for (int bc = 1; bc < cols - 1; bc += block_size) {
            int c_end = bc + block_size;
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

                    vfloat32m1_t up_l = __riscv_vle32_v_f32m1(up + c - 1, vl);
                    vfloat32m1_t up_m = __riscv_vle32_v_f32m1(up + c, vl);
                    vfloat32m1_t up_r = __riscv_vle32_v_f32m1(up + c + 1, vl);

                    vfloat32m1_t mid_l = __riscv_vle32_v_f32m1(mid + c - 1, vl);
                    vfloat32m1_t mid_m = __riscv_vle32_v_f32m1(mid + c, vl);
                    vfloat32m1_t mid_r = __riscv_vle32_v_f32m1(mid + c + 1, vl);

                    vfloat32m1_t down_l = __riscv_vle32_v_f32m1(down + c - 1, vl);
                    vfloat32m1_t down_m = __riscv_vle32_v_f32m1(down + c, vl);
                    vfloat32m1_t down_r = __riscv_vle32_v_f32m1(down + c + 1, vl);

                    vfloat32m1_t sum = __riscv_vfadd_vv_f32m1(up_l, up_m, vl);
                    sum = __riscv_vfadd_vv_f32m1(sum, up_r, vl);
                    sum = __riscv_vfadd_vv_f32m1(sum, mid_l, vl);
                    sum = __riscv_vfadd_vv_f32m1(sum, mid_m, vl);
                    sum = __riscv_vfadd_vv_f32m1(sum, mid_r, vl);
                    sum = __riscv_vfadd_vv_f32m1(sum, down_l, vl);
                    sum = __riscv_vfadd_vv_f32m1(sum, down_m, vl);
                    sum = __riscv_vfadd_vv_f32m1(sum, down_r, vl);

                    sum = __riscv_vfmul_vf_f32m1(sum, inv9, vl);
                    __riscv_vse32_v_f32m1(out + c, sum, vl);

                    c += (int)vl;
                }
            }
        }
    }

    for (int r = 0; r < rows; ++r) {
        dst[r * dst_stride] = src[r * src_stride];
        if (cols > 1) {
            dst[r * dst_stride + (cols - 1)] = src[r * src_stride + (cols - 1)];
        }
    }

    for (int c = 0; c < cols; ++c) {
        dst[c] = src[c];
        if (rows > 1) {
            dst[(rows - 1) * dst_stride + c] = src[(rows - 1) * src_stride + c];
        }
    }
}
