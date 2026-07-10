/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2204
 * Dataset record id: teacher::codenet_5017652237884f52_variant_b::grounded_direct_v1
 * sample_id: codenet_5017652237884f52_variant_b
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
void blocked_neighbor_smooth(const float *src, float *dst, int rows, int cols, int block_size) {
    if (rows <= 0 || cols <= 0 || block_size <= 0) {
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
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void blocked_neighbor_smooth(const float *src, float *dst, int rows, int cols, int block_size)
{
    if (rows <= 0 || cols <= 0 || block_size <= 0) {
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
                const float *row_ptr = src + r * cols;
                float *out_ptr = dst + r * cols;
                int has_up = (r > 0);
                int has_down = (r + 1 < rows);
                const float *up_ptr = has_up ? (row_ptr - cols) : (const float *)0;
                const float *down_ptr = has_down ? (row_ptr + cols) : (const float *)0;

                int vec_start = bc < 1 ? 1 : bc;
                int vec_end = c_end > (cols - 1) ? (cols - 1) : c_end;

                for (int c = bc; c < vec_start; ++c) {
                    float sum = row_ptr[c];
                    int count = 1;
                    if (has_up) {
                        sum += up_ptr[c];
                        ++count;
                    }
                    if (has_down) {
                        sum += down_ptr[c];
                        ++count;
                    }
                    if (c > 0) {
                        sum += row_ptr[c - 1];
                        ++count;
                    }
                    if (c + 1 < cols) {
                        sum += row_ptr[c + 1];
                        ++count;
                    }
                    out_ptr[c] = sum / (float)count;
                }

                if (vec_start < vec_end) {
                    int interior_count = 3 + has_up + has_down;
                    float inv_count = 1.0f / (float)interior_count;

                    int c = vec_start;
                    while (c < vec_end) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(vec_end - c));
                        vfloat32m1_t sum_v = __riscv_vle32_v_f32m1(row_ptr + c, vl);

                        if (has_up) {
                            vfloat32m1_t up_v = __riscv_vle32_v_f32m1(up_ptr + c, vl);
                            sum_v = __riscv_vfadd_vv_f32m1(sum_v, up_v, vl);
                        }
                        if (has_down) {
                            vfloat32m1_t down_v = __riscv_vle32_v_f32m1(down_ptr + c, vl);
                            sum_v = __riscv_vfadd_vv_f32m1(sum_v, down_v, vl);
                        }

                        vfloat32m1_t left_v = __riscv_vle32_v_f32m1(row_ptr + c - 1, vl);
                        vfloat32m1_t right_v = __riscv_vle32_v_f32m1(row_ptr + c + 1, vl);
                        sum_v = __riscv_vfadd_vv_f32m1(sum_v, left_v, vl);
                        sum_v = __riscv_vfadd_vv_f32m1(sum_v, right_v, vl);

                        vfloat32m1_t out_v = __riscv_vfmul_vf_f32m1(sum_v, inv_count, vl);
                        __riscv_vse32_v_f32m1(out_ptr + c, out_v, vl);

                        c += (int)vl;
                    }
                }

                for (int c = vec_end; c < c_end; ++c) {
                    float sum = row_ptr[c];
                    int count = 1;
                    if (has_up) {
                        sum += up_ptr[c];
                        ++count;
                    }
                    if (has_down) {
                        sum += down_ptr[c];
                        ++count;
                    }
                    if (c > 0) {
                        sum += row_ptr[c - 1];
                        ++count;
                    }
                    if (c + 1 < cols) {
                        sum += row_ptr[c + 1];
                        ++count;
                    }
                    out_ptr[c] = sum / (float)count;
                }
            }
        }
    }
}
