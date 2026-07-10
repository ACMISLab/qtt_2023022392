/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1904
 * Dataset record id: teacher::codenet_4432f8ae08fac685_variant_b::grounded_direct_v1
 * sample_id: codenet_4432f8ae08fac685_variant_b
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
void tiled_neighbor_accumulate(const float *src, float *dst, int rows, int cols, int tile_h, int tile_w) {
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0 || tile_h <= 0 || tile_w <= 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            float sum = src[r * cols + c];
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

            dst[r * cols + c] = sum / (float)count;
        }
    }

    for (int br = 0; br < rows; br += tile_h) {
        int r_end = br + tile_h;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int bc = 0; bc < cols; bc += tile_w) {
            int c_end = bc + tile_w;
            if (c_end > cols) {
                c_end = cols;
            }

            float block_sum = 0.0f;
            for (int r = br; r < r_end; ++r) {
                for (int c = bc; c < c_end; ++c) {
                    block_sum += dst[r * cols + c];
                }
            }

            int area = (r_end - br) * (c_end - bc);
            if (area <= 0) {
                continue;
            }

            float block_avg = block_sum / (float)area;
            if (block_avg > 0.0f) {
                for (int r0 = br + tile_h; r0 < rows; r0 += tile_h) {
                    int rr_end = r0 + tile_h;
                    if (rr_end > rows) {
                        rr_end = rows;
                    }

                    for (int r = r0; r < rr_end; ++r) {
                        for (int c = bc; c < c_end; ++c) {
                            dst[r * cols + c] += 0.1f * block_avg;
                        }
                    }
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void tiled_neighbor_accumulate(const float *src, float *dst, int rows, int cols, int tile_h, int tile_w) {
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0 || tile_h <= 0 || tile_w <= 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        int row_base = r * cols;
        if (r > 0 && (r + 1) < rows && cols > 2) {
            {
                int c = 0;
                float sum = src[row_base + c];
                int count = 1;
                sum += src[(r - 1) * cols + c];
                ++count;
                sum += src[(r + 1) * cols + c];
                ++count;
                sum += src[row_base + (c + 1)];
                ++count;
                dst[row_base + c] = sum / (float)count;
            }

            int c = 1;
            int interior = cols - 1;
            while (c < interior) {
                unsigned long vl = __riscv_vsetvl_e32m1((unsigned long)(interior - c));
                const float *p_center = src + row_base + c;
                vfloat32m1_t v_center = __riscv_vle32_v_f32m1(p_center, vl);
                vfloat32m1_t v_up = __riscv_vle32_v_f32m1(src + (r - 1) * cols + c, vl);
                vfloat32m1_t v_down = __riscv_vle32_v_f32m1(src + (r + 1) * cols + c, vl);
                vfloat32m1_t v_left = __riscv_vle32_v_f32m1(src + row_base + (c - 1), vl);
                vfloat32m1_t v_right = __riscv_vle32_v_f32m1(src + row_base + (c + 1), vl);

                vfloat32m1_t v_sum = __riscv_vfadd_vv_f32m1(v_center, v_up, vl);
                v_sum = __riscv_vfadd_vv_f32m1(v_sum, v_down, vl);
                v_sum = __riscv_vfadd_vv_f32m1(v_sum, v_left, vl);
                v_sum = __riscv_vfadd_vv_f32m1(v_sum, v_right, vl);
                vfloat32m1_t v_avg = __riscv_vfdiv_vf_f32m1(v_sum, 5.0f, vl);
                __riscv_vse32_v_f32m1(dst + row_base + c, v_avg, vl);
                c += (int)vl;
            }

            {
                int c_last = cols - 1;
                float sum = src[row_base + c_last];
                int count = 1;
                sum += src[(r - 1) * cols + c_last];
                ++count;
                sum += src[(r + 1) * cols + c_last];
                ++count;
                sum += src[row_base + (c_last - 1)];
                ++count;
                dst[row_base + c_last] = sum / (float)count;
            }
        } else {
            for (int c = 0; c < cols; ++c) {
                float sum = src[row_base + c];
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
                    sum += src[row_base + (c - 1)];
                    ++count;
                }
                if (c + 1 < cols) {
                    sum += src[row_base + (c + 1)];
                    ++count;
                }

                dst[row_base + c] = sum / (float)count;
            }
        }
    }

    for (int br = 0; br < rows; br += tile_h) {
        int r_end = br + tile_h;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int bc = 0; bc < cols; bc += tile_w) {
            int c_end = bc + tile_w;
            if (c_end > cols) {
                c_end = cols;
            }

            float block_sum = 0.0f;
            for (int r = br; r < r_end; ++r) {
                int base = r * cols;
                for (int c = bc; c < c_end; ++c) {
                    block_sum += dst[base + c];
                }
            }

            int area = (r_end - br) * (c_end - bc);
            if (area <= 0) {
                continue;
            }

            float block_avg = block_sum / (float)area;
            if (block_avg > 0.0f) {
                float delta = 0.1f * block_avg;
                for (int r0 = br + tile_h; r0 < rows; r0 += tile_h) {
                    int rr_end = r0 + tile_h;
                    if (rr_end > rows) {
                        rr_end = rows;
                    }

                    for (int r = r0; r < rr_end; ++r) {
                        int c = bc;
                        int base = r * cols;
                        while (c < c_end) {
                            unsigned long vl = __riscv_vsetvl_e32m1((unsigned long)(c_end - c));
                            vfloat32m1_t v_dst = __riscv_vle32_v_f32m1(dst + base + c, vl);
                            v_dst = __riscv_vfadd_vf_f32m1(v_dst, delta, vl);
                            __riscv_vse32_v_f32m1(dst + base + c, v_dst, vl);
                            c += (int)vl;
                        }
                    }
                }
            }
        }
    }
}
