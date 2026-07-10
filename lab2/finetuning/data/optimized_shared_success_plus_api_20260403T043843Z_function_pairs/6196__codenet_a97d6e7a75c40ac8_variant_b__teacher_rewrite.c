/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6196
 * Dataset record id: teacher::codenet_a97d6e7a75c40ac8_variant_b::whitelist_strict_v1
 * sample_id: codenet_a97d6e7a75c40ac8_variant_b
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
int summarize_blocks_and_check_order(const int *matrix, int rows, int cols, int stride,
                                     int block_h, int block_w,
                                     int *block_sums, int out_stride) {
    if (matrix == 0 || block_sums == 0) return 0;
    if (rows <= 0 || cols <= 0 || stride < cols) return 0;
    if (block_h <= 0 || block_w <= 0) return 0;

    int out_rows = rows / block_h;
    int out_cols = cols / block_w;
    if (out_rows <= 0 || out_cols <= 0 || out_stride < out_cols) return 0;

    for (int br = 0; br < out_rows; ++br) {
        int base_r = br * block_h;
        for (int bc = 0; bc < out_cols; ++bc) {
            int base_c = bc * block_w;
            int sum = 0;
            for (int r = 0; r < block_h; ++r) {
                const int *p = matrix + (base_r + r) * stride + base_c;
                for (int c = 0; c < block_w; ++c) {
                    sum += p[c];
                }
            }
            block_sums[br * out_stride + bc] = sum;
        }
    }

    for (int r = 0; r < out_rows; ++r) {
        for (int c = 1; c < out_cols; ++c) {
            if (block_sums[r * out_stride + c] < block_sums[r * out_stride + (c - 1)]) {
                return 0;
            }
        }
    }

    for (int c = 0; c < out_cols; ++c) {
        for (int r = 1; r < out_rows; ++r) {
            if (block_sums[r * out_stride + c] < block_sums[(r - 1) * out_stride + c]) {
                return 0;
            }
        }
    }

    return 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int summarize_blocks_and_check_order(const int *matrix, int rows, int cols, int stride, int block_h, int block_w, int *block_sums, int out_stride)
{
    if (matrix == 0 || block_sums == 0) return 0;
    if (rows <= 0 || cols <= 0 || stride < cols) return 0;
    if (block_h <= 0 || block_w <= 0) return 0;

    int out_rows = rows / block_h;
    int out_cols = cols / block_w;
    if (out_rows <= 0 || out_cols <= 0 || out_stride < out_cols) return 0;

    size_t vlw = __riscv_vsetvl_e32m1((size_t)block_w);
    vuint32m1_t vidx = __riscv_vid_v_u32m1(vlw);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlw);

    for (int br = 0; br < out_rows; ++br) {
        int base_r = br * block_h;
        for (int bc = 0; bc < out_cols; ++bc) {
            int base_c = bc * block_w;
            vint32m1_t vacc = vzero;

            for (int r = 0; r < block_h; ++r) {
                const int *p = matrix + (base_r + r) * stride + base_c;
                int c = 0;
                while (c < block_w) {
                    int rem = block_w - c;
                    vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vidx, (uint32_t)rem, vlw);
                    vint32m1_t v = __riscv_vle32_v_i32m1_m(m, (const int32_t *)(p + c), vlw);
                    v = __riscv_vmerge_vvm_i32m1(vzero, v, m, vlw);
                    vacc = __riscv_vadd_vv_i32m1(vacc, v, vlw);
                    c += (int)vlw;
                }
            }

            vint32m1_t vtot = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlw);
            block_sums[br * out_stride + bc] = __riscv_vmv_x_s_i32m1_i32(vtot);
        }
    }

    for (int r = 0; r < out_rows; ++r) {
        for (int c = 1; c < out_cols; ++c) {
            if (block_sums[r * out_stride + c] < block_sums[r * out_stride + (c - 1)]) {
                return 0;
            }
        }
    }

    for (int c = 0; c < out_cols; ++c) {
        for (int r = 1; r < out_rows; ++r) {
            if (block_sums[r * out_stride + c] < block_sums[(r - 1) * out_stride + c]) {
                return 0;
            }
        }
    }

    return 1;
}
