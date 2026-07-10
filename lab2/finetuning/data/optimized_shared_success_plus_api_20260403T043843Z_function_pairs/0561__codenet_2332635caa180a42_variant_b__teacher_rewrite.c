/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0561
 * Dataset record id: teacher::codenet_2332635caa180a42_variant_b::grounded_direct_v1
 * sample_id: codenet_2332635caa180a42_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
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
void refine_block_matrix(const float *src, float *dst, int rows, int cols, int block_h, int block_w, int gap) {
    if (!src || !dst || rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0 || gap <= 0) {
        return;
    }

    for (int br = 0; br < rows; br += block_h) {
        int r_end = br + block_h;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int bc = 0; bc < cols; bc += block_w) {
            int c_end = bc + block_w;
            if (c_end > cols) {
                c_end = cols;
            }

            for (int r = br; r < r_end; ++r) {
                for (int c = bc; c < c_end; ++c) {
                    float sum = src[r * cols + c];
                    int count = 1;

                    if (r - gap >= 0) {
                        sum += src[(r - gap) * cols + c];
                        ++count;
                    }
                    if (r + gap < rows) {
                        sum += src[(r + gap) * cols + c];
                        ++count;
                    }
                    if (c - gap >= 0) {
                        sum += src[r * cols + (c - gap)];
                        ++count;
                    }
                    if (c + gap < cols) {
                        sum += src[r * cols + (c + gap)];
                        ++count;
                    }

                    dst[r * cols + c] = sum / (float)count;
                }
            }

            for (int r = br; r < r_end; ++r) {
                for (int c = bc + gap; c < c_end; ++c) {
                    float value = dst[r * cols + c];
                    int k = c;

                    while (k - gap >= bc && dst[r * cols + (k - gap)] > value) {
                        dst[r * cols + k] = dst[r * cols + (k - gap)];
                        k -= gap;
                    }

                    dst[r * cols + k] = value;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void refine_block_matrix(const float *src, float *dst, int rows, int cols, int block_h, int block_w, int gap)
{
    if (!src || !dst || rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0 || gap <= 0) {
        return;
    }

    int can_vectorize = (src != dst);

    for (int br = 0; br < rows; br += block_h) {
        int r_end = br + block_h;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int bc = 0; bc < cols; bc += block_w) {
            int c_end = bc + block_w;
            if (c_end > cols) {
                c_end = cols;
            }

            for (int r = br; r < r_end; ++r) {
                int row_base = r * cols;
                const float *row_ptr = src + row_base;
                float *dst_row_ptr = dst + row_base;

                int has_up = (r - gap >= 0);
                int has_down = (r + gap < rows);
                const float *up_ptr = has_up ? (src + (r - gap) * cols) : (const float *)0;
                const float *down_ptr = has_down ? (src + (r + gap) * cols) : (const float *)0;

                int interior_start = bc;
                if (interior_start < gap) {
                    interior_start = gap;
                }
                if (interior_start > c_end) {
                    interior_start = c_end;
                }

                int interior_end = c_end;
                int right_limit = cols - gap;
                if (interior_end > right_limit) {
                    interior_end = right_limit;
                }
                if (interior_end < interior_start) {
                    interior_end = interior_start;
                }

                if (!can_vectorize) {
                    interior_start = c_end;
                    interior_end = c_end;
                }

                for (int c = bc; c < interior_start; ++c) {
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
                    if (c - gap >= 0) {
                        sum += row_ptr[c - gap];
                        ++count;
                    }
                    if (c + gap < cols) {
                        sum += row_ptr[c + gap];
                        ++count;
                    }

                    dst_row_ptr[c] = sum / (float)count;
                }

                int vec_count = 1 + has_up + has_down + 2;
                float inv_vec_count = 1.0f / (float)vec_count;
                int c = interior_start;
                while (c < interior_end) {
                    unsigned long vl = __riscv_vsetvl_e32m1((unsigned long)(interior_end - c));

                    vfloat32m1_t v_sum = __riscv_vle32_v_f32m1(row_ptr + c, vl);

                    if (has_up) {
                        vfloat32m1_t v_up = __riscv_vle32_v_f32m1(up_ptr + c, vl);
                        v_sum = __riscv_vfadd_vv_f32m1(v_sum, v_up, vl);
                    }
                    if (has_down) {
                        vfloat32m1_t v_down = __riscv_vle32_v_f32m1(down_ptr + c, vl);
                        v_sum = __riscv_vfadd_vv_f32m1(v_sum, v_down, vl);
                    }

                    vfloat32m1_t v_left = __riscv_vle32_v_f32m1(row_ptr + c - gap, vl);
                    vfloat32m1_t v_right = __riscv_vle32_v_f32m1(row_ptr + c + gap, vl);
                    v_sum = __riscv_vfadd_vv_f32m1(v_sum, v_left, vl);
                    v_sum = __riscv_vfadd_vv_f32m1(v_sum, v_right, vl);

                    v_sum = __riscv_vfmul_vf_f32m1(v_sum, inv_vec_count, vl);
                    __riscv_vse32_v_f32m1(dst_row_ptr + c, v_sum, vl);

                    c += (int)vl;
                }

                for (int c_tail = interior_end; c_tail < c_end; ++c_tail) {
                    float sum = row_ptr[c_tail];
                    int count = 1;

                    if (has_up) {
                        sum += up_ptr[c_tail];
                        ++count;
                    }
                    if (has_down) {
                        sum += down_ptr[c_tail];
                        ++count;
                    }
                    if (c_tail - gap >= 0) {
                        sum += row_ptr[c_tail - gap];
                        ++count;
                    }
                    if (c_tail + gap < cols) {
                        sum += row_ptr[c_tail + gap];
                        ++count;
                    }

                    dst_row_ptr[c_tail] = sum / (float)count;
                }
            }

            for (int r = br; r < r_end; ++r) {
                int row_base = r * cols;
                for (int c = bc + gap; c < c_end; ++c) {
                    float value = dst[row_base + c];
                    int k = c;

                    while (k - gap >= bc && dst[row_base + (k - gap)] > value) {
                        dst[row_base + k] = dst[row_base + (k - gap)];
                        k -= gap;
                    }

                    dst[row_base + k] = value;
                }
            }
        }
    }
}
