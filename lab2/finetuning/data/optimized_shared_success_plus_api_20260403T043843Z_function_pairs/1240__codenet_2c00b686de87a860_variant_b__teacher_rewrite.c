/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1240
 * Dataset record id: teacher::codenet_2c00b686de87a860_variant_b::grounded_direct_v1
 * sample_id: codenet_2c00b686de87a860_variant_b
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
void blocked_neighbor_mirror_filter(const float *src, float *dst, int rows, int cols, int block_size)
{
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0 || block_size <= 0) {
        return;
    }

    for (int br = 0; br < rows; br += block_size) {
        int r_end = br + block_size;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int bc = 0; bc < cols; bc += block_size) {
            int c_end = bc + block_size;
            if (c_end > cols) {
                c_end = cols;
            }

            for (int r = br; r < r_end; ++r) {
                for (int c = bc; c < c_end; ++c) {
                    int idx = r * cols + c;
                    float sum = src[idx];
                    int count = 1;

                    if (r > 0) {
                        sum += src[(r - 1) * cols + c];
                        ++count;
                    }
                    if (r + 1 < rows) {
                        sum += src[(r + 1) * cols + c];
                        ++count;
                    }
                    if (c > 0) {
                        sum += src[r * cols + (c - 1)];
                        ++count;
                    }
                    if (c + 1 < cols) {
                        sum += src[r * cols + (c + 1)];
                        ++count;
                    }

                    int mirror_idx = (rows - 1 - r) * cols + (cols - 1 - c);
                    dst[idx] = 0.5f * ((sum / (float)count) + src[mirror_idx]);
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void blocked_neighbor_mirror_filter(const float *src, float *dst, int rows, int cols, int block_size)
{
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0 || block_size <= 0) {
        return;
    }

    for (int br = 0; br < rows; br += block_size) {
        int r_end = br + block_size;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int bc = 0; bc < cols; bc += block_size) {
            int c_end = bc + block_size;
            if (c_end > cols) {
                c_end = cols;
            }

            for (int r = br; r < r_end; ++r) {
                int row_base = r * cols;
                int mirror_row_base = (rows - 1 - r) * cols;

                int vec_start = c_end;
                int vec_end = c_end;
                if (r > 0 && r + 1 < rows && cols > 2) {
                    vec_start = (bc > 1) ? bc : 1;
                    vec_end = (c_end < (cols - 1)) ? c_end : (cols - 1);
                    if (vec_start > vec_end) {
                        vec_start = vec_end;
                    }
                }

                for (int c = bc; c < vec_start; ++c) {
                    int idx = row_base + c;
                    float sum = src[idx];
                    int count = 1;

                    if (r > 0) {
                        sum += src[idx - cols];
                        ++count;
                    }
                    if (r + 1 < rows) {
                        sum += src[idx + cols];
                        ++count;
                    }
                    if (c > 0) {
                        sum += src[idx - 1];
                        ++count;
                    }
                    if (c + 1 < cols) {
                        sum += src[idx + 1];
                        ++count;
                    }

                    int mirror_idx = mirror_row_base + (cols - 1 - c);
                    dst[idx] = 0.5f * ((sum / (float)count) + src[mirror_idx]);
                }

                int c = vec_start;
                while (c < vec_end) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(vec_end - c));

                    const float *center_ptr = src + row_base + c;
                    const float *up_ptr = src + (row_base - cols) + c;
                    const float *down_ptr = src + (row_base + cols) + c;
                    const float *left_ptr = src + row_base + (c - 1);
                    const float *right_ptr = src + row_base + (c + 1);
                    const float *mirror_ptr = src + mirror_row_base + (cols - 1 - c);

                    vfloat32m1_t v_center = __riscv_vle32_v_f32m1(center_ptr, vl);
                    vfloat32m1_t v_up = __riscv_vle32_v_f32m1(up_ptr, vl);
                    vfloat32m1_t v_down = __riscv_vle32_v_f32m1(down_ptr, vl);
                    vfloat32m1_t v_left = __riscv_vle32_v_f32m1(left_ptr, vl);
                    vfloat32m1_t v_right = __riscv_vle32_v_f32m1(right_ptr, vl);
                    vfloat32m1_t v_mirror = __riscv_vlse32_v_f32m1(mirror_ptr, -(long)sizeof(float), vl);

                    vfloat32m1_t v_sum = __riscv_vfadd_vv_f32m1(v_center, v_up, vl);
                    v_sum = __riscv_vfadd_vv_f32m1(v_sum, v_down, vl);
                    v_sum = __riscv_vfadd_vv_f32m1(v_sum, v_left, vl);
                    v_sum = __riscv_vfadd_vv_f32m1(v_sum, v_right, vl);

                    vfloat32m1_t v_avg = __riscv_vfmul_vf_f32m1(v_sum, 0.2f, vl);
                    vfloat32m1_t v_out = __riscv_vfadd_vv_f32m1(v_avg, v_mirror, vl);
                    v_out = __riscv_vfmul_vf_f32m1(v_out, 0.5f, vl);
                    __riscv_vse32_v_f32m1(dst + row_base + c, v_out, vl);

                    c += (int)vl;
                }

                for (int c_tail = vec_end; c_tail < c_end; ++c_tail) {
                    int idx = row_base + c_tail;
                    float sum = src[idx];
                    int count = 1;

                    if (r > 0) {
                        sum += src[idx - cols];
                        ++count;
                    }
                    if (r + 1 < rows) {
                        sum += src[idx + cols];
                        ++count;
                    }
                    if (c_tail > 0) {
                        sum += src[idx - 1];
                        ++count;
                    }
                    if (c_tail + 1 < cols) {
                        sum += src[idx + 1];
                        ++count;
                    }

                    int mirror_idx = mirror_row_base + (cols - 1 - c_tail);
                    dst[idx] = 0.5f * ((sum / (float)count) + src[mirror_idx]);
                }
            }
        }
    }
}
