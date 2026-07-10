/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6584
 * Dataset record id: teacher::codenet_18cb09d616e023d4_variant_a::typed_lane_retry_v1
 * sample_id: codenet_18cb09d616e023d4_variant_a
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
int fission_stack_reduce(const float *src, int src_stride,
                         float *dst, int dst_stride,
                         int rows, int cols, int col_step,
                         int *dst_len, float threshold,
                         float *row_sum) {
    int total_added = 0;

    if (col_step < 1) {
        col_step = 1;
    }
    if (rows <= 0 || cols <= 0 || src_stride <= 0 || dst_stride <= 0) {
        return 0;
    }

    for (int i = 0; i < rows; ++i) {
        int write_pos = dst_len[i];
        float sum = 0.0f;
        int src_base = i * src_stride;
        int dst_base = i * dst_stride;

        for (int j = 0; j < cols; j += col_step) {
            float v = src[src_base + j];
            sum += v;

            if (v >= threshold && write_pos < dst_stride) {
                dst[dst_base + write_pos] = v;
                ++write_pos;
                ++total_added;
            }
        }

        dst_len[i] = write_pos;
        if (row_sum != 0) {
            row_sum[i] = sum;
        }
    }

    return total_added;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int fission_stack_reduce(const float *src, int src_stride, float *dst, int dst_stride, int rows, int cols, int col_step, int *dst_len, float threshold, float *row_sum)
{
    int total_added = 0;

    if (col_step < 1) {
        col_step = 1;
    }
    if (rows <= 0 || cols <= 0 || src_stride <= 0 || dst_stride <= 0) {
        return 0;
    }

    const int logical_cols = (cols + col_step - 1) / col_step;
    const long stride_bytes = (long)col_step * (long)sizeof(float);
    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)logical_cols);

    for (int i = 0; i < rows; ++i) {
        const float *src_row = src + (i * src_stride);
        float *dst_row = dst + (i * dst_stride);
        int write_pos = dst_len[i];

        vfloat32m1_t vacc = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);

        int idx = 0;
        int j = 0;
        while (idx < logical_cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(logical_cols - idx));

            vfloat32m1_t v;
            if (col_step == 1) {
                v = __riscv_vle32_v_f32m1(src_row + j, vl);
            } else {
                v = __riscv_vlse32_v_f32m1(src_row + j, stride_bytes, vl);
            }

            vacc = __riscv_vfadd_vv_f32m1(vacc, v, vl);

            if (write_pos < dst_stride) {
                vbool32_t m = __riscv_vmfge_vf_f32m1_b32(v, threshold, vl);
                size_t count = __riscv_vcpop_m_b32(m, vl);
                if (count) {
                    int remaining = dst_stride - write_pos;
                    if (remaining > 0) {
                        size_t store_count = count < (size_t)remaining ? count : (size_t)remaining;
                        vfloat32m1_t packed = __riscv_vcompress_vm_f32m1(v, m, vl);
                        __riscv_vse32_v_f32m1(dst_row + write_pos, packed, store_count);
                        write_pos += (int)store_count;
                        total_added += (int)store_count;
                    }
                }
            }

            idx += (int)vl;
            j += (col_step == 1) ? (int)vl : ((int)vl * col_step);
        }

        vfloat32m1_t red_init = __riscv_vfmv_v_f_f32m1(0.0f, 1);
        vfloat32m1_t red = __riscv_vfredusum_vs_f32m1_f32m1(vacc, red_init, vlmax);
        float sum = __riscv_vfmv_f_s_f32m1_f32(red);

        dst_len[i] = write_pos;
        if (row_sum != 0) {
            row_sum[i] = sum;
        }
    }

    return total_added;
}
