/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5387
 * Dataset record id: teacher::codenet_d6330f13257e2aad_variant_b::grounded_direct_v1
 * sample_id: codenet_d6330f13257e2aad_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
int accumulate_blocked_triband(const int *src, int *dst, int rows, int cols, int block_h, int block_w) {
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0) {
        return 0;
    }

    if (block_h <= 0) block_h = 8;
    if (block_w <= 0) block_w = 8;

    int written = 0;

    for (int br = 0; br < rows; br += block_h) {
        int r_end = br + block_h;
        if (r_end > rows) r_end = rows;

        for (int bc = 0; bc < cols; bc += block_w) {
            int c_end = bc + block_w;
            if (c_end > cols) c_end = cols;

            for (int r = br; r < r_end; ++r) {
                int t0 = 0, t1 = 0, t2 = 0;

                for (int c = bc; c < c_end; ++c) {
                    int idx = r * cols + c;

                    int neigh = src[idx];
                    if (r > 0) neigh += src[(r - 1) * cols + c];
                    if (r + 1 < rows) neigh += src[(r + 1) * cols + c];
                    if (c > 0) neigh += src[idx - 1];

                    int next_t = neigh + t0 + t1 + t2;
                    t0 = t1;
                    t1 = t2;
                    t2 = next_t;

                    dst[idx] = t2;
                    ++written;
                }
            }
        }
    }

    return written;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int accumulate_blocked_triband(const int *src, int *dst, int rows, int cols, int block_h, int block_w)
{
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0) {
        return 0;
    }

    if (block_h <= 0) block_h = 8;
    if (block_w <= 0) block_w = 8;

    int written = 0;
    const ptrdiff_t row_stride_bytes = (ptrdiff_t)cols * (ptrdiff_t)sizeof(int);

    for (int br = 0; br < rows; br += block_h) {
        int r_end = br + block_h;
        if (r_end > rows) r_end = rows;

        for (int bc = 0; bc < cols; bc += block_w) {
            int c_end = bc + block_w;
            if (c_end > cols) c_end = cols;

            for (int r = br; r < r_end; ) {
                if (r == 0 || r == rows - 1) {
                    int t0 = 0, t1 = 0, t2 = 0;
                    const int row_base = r * cols;
                    for (int c = bc; c < c_end; ++c) {
                        const int idx = row_base + c;
                        int neigh = src[idx];
                        if (r > 0) neigh += src[idx - cols];
                        if (r + 1 < rows) neigh += src[idx + cols];
                        if (c > 0) neigh += src[idx - 1];

                        const int next_t = neigh + t0 + t1 + t2;
                        t0 = t1;
                        t1 = t2;
                        t2 = next_t;
                        dst[idx] = t2;
                        ++written;
                    }
                    ++r;
                    continue;
                }

                int r_vec_end = r_end;
                if (r_vec_end > rows - 1) r_vec_end = rows - 1; // exclude last row
                size_t vl = __riscv_vsetvl_e32m1((size_t)(r_vec_end - r));

                vint32m1_t vt0 = __riscv_vmv_v_x_i32m1(0, vl);
                vint32m1_t vt1 = __riscv_vmv_v_x_i32m1(0, vl);
                vint32m1_t vt2 = __riscv_vmv_v_x_i32m1(0, vl);

                for (int c = bc; c < c_end; ++c) {
                    const int *p_cur = src + (ptrdiff_t)r * (ptrdiff_t)cols + c;
                    vint32m1_t vneigh = __riscv_vlse32_v_i32m1((const int32_t *)p_cur, row_stride_bytes, vl);

                    const int *p_top = p_cur - cols;
                    const int *p_bot = p_cur + cols;
                    vint32m1_t vtop = __riscv_vlse32_v_i32m1((const int32_t *)p_top, row_stride_bytes, vl);
                    vint32m1_t vbot = __riscv_vlse32_v_i32m1((const int32_t *)p_bot, row_stride_bytes, vl);
                    vneigh = __riscv_vadd_vv_i32m1(vneigh, vtop, vl);
                    vneigh = __riscv_vadd_vv_i32m1(vneigh, vbot, vl);

                    if (c > 0) {
                        const int *p_left = p_cur - 1;
                        vint32m1_t vleft = __riscv_vlse32_v_i32m1((const int32_t *)p_left, row_stride_bytes, vl);
                        vneigh = __riscv_vadd_vv_i32m1(vneigh, vleft, vl);
                    }

                    vint32m1_t vnext = __riscv_vadd_vv_i32m1(vneigh, vt0, vl);
                    vnext = __riscv_vadd_vv_i32m1(vnext, vt1, vl);
                    vnext = __riscv_vadd_vv_i32m1(vnext, vt2, vl);

                    vt0 = vt1;
                    vt1 = vt2;
                    vt2 = vnext;

                    int *p_dst = dst + (ptrdiff_t)r * (ptrdiff_t)cols + c;
                    __riscv_vsse32_v_i32m1((int32_t *)p_dst, row_stride_bytes, vt2, vl);
                    written += (int)vl;
                }

                r += (int)vl;
            }
        }
    }

    return written;
}
