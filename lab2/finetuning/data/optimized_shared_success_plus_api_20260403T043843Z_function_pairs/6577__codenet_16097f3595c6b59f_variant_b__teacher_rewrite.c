/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6577
 * Dataset record id: teacher::codenet_16097f3595c6b59f_variant_b::typed_lane_retry_v1
 * sample_id: codenet_16097f3595c6b59f_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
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
int compute_block_xor_map(const int *src, int rows, int cols, int src_stride,
                          int block_h, int block_w,
                          int *dst, int dst_stride)
{
    if (src == 0 || dst == 0) return 0;
    if (rows <= 0 || cols <= 0 || src_stride < cols) return 0;
    if (block_h <= 0 || block_w <= 0) return 0;

    int out_rows = (rows + block_h - 1) / block_h;
    int out_cols = (cols + block_w - 1) / block_w;
    if (dst_stride < out_cols) return 0;

    int total = 0;
    for (int br = 0; br < out_rows; ++br) {
        int r_begin = br * block_h;
        int r_end = r_begin + block_h;
        if (r_end > rows) r_end = rows;

        int *dst_row = dst + br * dst_stride;
        for (int bc = 0; bc < out_cols; ++bc) {
            int c_begin = bc * block_w;
            int c_end = c_begin + block_w;
            if (c_end > cols) c_end = cols;

            int x = 0;
            for (int r = r_begin; r < r_end; ++r) {
                const int *p = src + r * src_stride + c_begin;
                for (int c = c_begin; c < c_end; ++c) {
                    x ^= p[c - c_begin];
                }
            }

            dst_row[bc] = x;
            total ^= x;
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int compute_block_xor_map(const int *src, int rows, int cols, int src_stride, int block_h, int block_w, int *dst, int dst_stride)
{
    if (src == 0 || dst == 0) return 0;
    if (rows <= 0 || cols <= 0 || src_stride < cols) return 0;
    if (block_h <= 0 || block_w <= 0) return 0;

    int out_rows = (rows + block_h - 1) / block_h;
    int out_cols = (cols + block_w - 1) / block_w;
    if (dst_stride < out_cols) return 0;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);

    int total = 0;
    for (int br = 0; br < out_rows; ++br) {
        int r_begin = br * block_h;
        int r_end = r_begin + block_h;
        if (r_end > rows) r_end = rows;

        int *dst_row = dst + br * dst_stride;
        for (int bc = 0; bc < out_cols; ++bc) {
            int c_begin = bc * block_w;
            int c_end = c_begin + block_w;
            if (c_end > cols) c_end = cols;

            int x = 0;
            int span = c_end - c_begin;

            vint32m1_t v_acc = __riscv_vmv_v_x_i32m1(0, vlmax);
            for (int r = r_begin; r < r_end; ++r) {
                const int *p = src + r * src_stride + c_begin;
                int processed = 0;
                while (processed < span) {
                    int remaining = span - processed;
                    size_t active = (remaining > (int)vlmax) ? vlmax : (size_t)remaining;
                    vbool32_t m_active =
                        __riscv_vmsltu_vx_u32m1_b32(vid, (unsigned int)active, vlmax);
                    vint32m1_t v = __riscv_vle32_v_i32m1_m(m_active, (const int32_t *)(p + processed), vlmax);
                    v_acc = __riscv_vxor_vv_i32m1(v_acc, v, vlmax);
                    processed += (int)active;
                }
            }

            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, 1);
            vint32m1_t vred = __riscv_vredxor_vs_i32m1_i32m1(v_acc, vzero, vlmax);
            x = __riscv_vmv_x_s_i32m1_i32(vred);

            dst_row[bc] = x;
            total ^= x;
        }
    }

    return total;
}
