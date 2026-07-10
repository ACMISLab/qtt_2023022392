/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4853
 * Dataset record id: teacher::codenet_be12523020137f59_variant_b::grounded_direct_v1
 * sample_id: codenet_be12523020137f59_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
int compute_neighborhood_response(const int *src, int rows, int cols, int src_stride,
                                  int *dst, int dst_stride, int threshold) {
    int r, c;
    int hit_count = 0;

    if (!src || !dst || rows <= 0 || cols <= 0 || src_stride < cols || dst_stride < cols) {
        return 0;
    }

    for (r = 0; r < rows; ++r) {
        for (c = 0; c < cols; ++c) {
            dst[r * dst_stride + c] = 0;
        }
    }

    for (r = 1; r < rows - 1; ++r) {
        for (c = 1; c < cols - 1; ++c) {
            int sum = 0;
            int dr, dc;

            for (dr = -1; dr <= 1; ++dr) {
                const int *row_ptr = src + (r + dr) * src_stride + (c - 1);
                for (dc = 0; dc < 3; ++dc) {
                    sum += row_ptr[dc];
                }
            }

            {
                int center = src[r * src_stride + c];
                int response = sum - 9 * center;
                dst[r * dst_stride + c] = response;
                if (response > threshold) {
                    ++hit_count;
                }
            }
        }
    }

    return hit_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int compute_neighborhood_response(const int *src, int rows, int cols, int src_stride, int *dst, int dst_stride, int threshold)
{
    int r, c;
    int hit_count = 0;

    if (!src || !dst || rows <= 0 || cols <= 0 || src_stride < cols || dst_stride < cols) {
        return 0;
    }

    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vhit = vzero;

    for (r = 0; r < rows; ++r) {
        int *drow = dst + r * dst_stride;
        int remaining = cols;
        int offset = 0;
        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
            __riscv_vse32_v_i32m1((int32_t *)(drow + offset), vzero, vl);
            offset += (int)vl;
            remaining -= (int)vl;
        }
    }

    for (r = 1; r < rows - 1; ++r) {
        const int *top = src + (r - 1) * src_stride;
        const int *mid = src + r * src_stride;
        const int *bot = src + (r + 1) * src_stride;
        int *drow = dst + r * dst_stride;

        c = 1;
        while (c < cols - 1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));

            vint32m1_t vtl = __riscv_vle32_v_i32m1((const int32_t *)(top + c - 1), vl);
            vint32m1_t vtc = __riscv_vle32_v_i32m1((const int32_t *)(top + c), vl);
            vint32m1_t vtr = __riscv_vle32_v_i32m1((const int32_t *)(top + c + 1), vl);

            vint32m1_t vml = __riscv_vle32_v_i32m1((const int32_t *)(mid + c - 1), vl);
            vint32m1_t vmc = __riscv_vle32_v_i32m1((const int32_t *)(mid + c), vl);
            vint32m1_t vmr = __riscv_vle32_v_i32m1((const int32_t *)(mid + c + 1), vl);

            vint32m1_t vbl = __riscv_vle32_v_i32m1((const int32_t *)(bot + c - 1), vl);
            vint32m1_t vbc = __riscv_vle32_v_i32m1((const int32_t *)(bot + c), vl);
            vint32m1_t vbr = __riscv_vle32_v_i32m1((const int32_t *)(bot + c + 1), vl);

            vint32m1_t sum = __riscv_vadd_vv_i32m1(vtl, vtc, vl);
            sum = __riscv_vadd_vv_i32m1(sum, vtr, vl);
            sum = __riscv_vadd_vv_i32m1(sum, vml, vl);
            sum = __riscv_vadd_vv_i32m1(sum, vmc, vl);
            sum = __riscv_vadd_vv_i32m1(sum, vmr, vl);
            sum = __riscv_vadd_vv_i32m1(sum, vbl, vl);
            sum = __riscv_vadd_vv_i32m1(sum, vbc, vl);
            sum = __riscv_vadd_vv_i32m1(sum, vbr, vl);

            vint32m1_t vneg9c = __riscv_vmul_vx_i32m1(vmc, -9, vl);
            vint32m1_t vresp = __riscv_vadd_vv_i32m1(sum, vneg9c, vl);

            vbool32_t mhit = __riscv_vmsgt_vx_i32m1_b32(vresp, threshold, vl);
            vhit = __riscv_vadd_vx_i32m1_m(mhit, vhit, 1, vl);
            __riscv_vse32_v_i32m1((int32_t *)(drow + c), vresp, vl);

            c += (int)vl;
        }
    }

    vint32m1_t vres = __riscv_vredsum_vs_i32m1_i32m1(vhit, vzero, vlmax);
    hit_count = (int)__riscv_vmv_x_s_i32m1_i32(vres);
    return hit_count;
}
