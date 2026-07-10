/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0396
 * Dataset record id: teacher::codenet_07ee0c119769aabb_variant_b::grounded_direct_v1
 * sample_id: codenet_07ee0c119769aabb_variant_b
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
void box_sum3x3_blocked(const int *src, int *dst, int rows, int cols, int src_stride, int dst_stride)
{
    if (rows <= 0 || cols <= 0) {
        return;
    }

    if (rows < 3 || cols < 3) {
        for (int r = 0; r < rows; ++r) {
            const int *ps = src + r * src_stride;
            int *pd = dst + r * dst_stride;
            for (int c = 0; c < cols; ++c) {
                pd[c] = ps[c];
            }
        }
        return;
    }

    const int tile = 16;

    const int *src_top = src;
    const int *src_bottom = src + (rows - 1) * src_stride;
    int *dst_top = dst;
    int *dst_bottom = dst + (rows - 1) * dst_stride;

    for (int c = 0; c < cols; ++c) {
        dst_top[c] = src_top[c];
        dst_bottom[c] = src_bottom[c];
    }

    for (int r = 1; r < rows - 1; ++r) {
        const int *ps = src + r * src_stride;
        int *pd = dst + r * dst_stride;
        pd[0] = ps[0];
        pd[cols - 1] = ps[cols - 1];
    }

    for (int br = 1; br < rows - 1; br += tile) {
        int r_end = br + tile;
        if (r_end > rows - 1) {
            r_end = rows - 1;
        }

        for (int bc = 1; bc < cols - 1; bc += tile) {
            int c_end = bc + tile;
            if (c_end > cols - 1) {
                c_end = cols - 1;
            }

            for (int r = br; r < r_end; ++r) {
                const int *p0 = src + (r - 1) * src_stride;
                const int *p1 = src + r * src_stride;
                const int *p2 = src + (r + 1) * src_stride;
                int *pd = dst + r * dst_stride;

                for (int c = bc; c < c_end; ++c) {
                    int sum = p0[c - 1] + p0[c] + p0[c + 1]
                            + p1[c - 1] + p1[c] + p1[c + 1]
                            + p2[c - 1] + p2[c] + p2[c + 1];
                    pd[c] = sum;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void box_sum3x3_blocked(const int *src, int *dst, int rows, int cols, int src_stride, int dst_stride)
{
    if (rows <= 0 || cols <= 0) {
        return;
    }

    if (rows < 3 || cols < 3) {
        for (int r = 0; r < rows; ++r) {
            const int *ps = src + r * src_stride;
            int *pd = dst + r * dst_stride;
            int c = 0;
            while (c < cols) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
                vint32m1_t v = __riscv_vle32_v_i32m1(ps + c, vl);
                __riscv_vse32_v_i32m1(pd + c, v, vl);
                c += (int)vl;
            }
        }
        return;
    }

    const int tile = 16;

    const int *src_top = src;
    const int *src_bottom = src + (rows - 1) * src_stride;
    int *dst_top = dst;
    int *dst_bottom = dst + (rows - 1) * dst_stride;

    int c = 0;
    while (c < cols) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
        vint32m1_t vtop = __riscv_vle32_v_i32m1(src_top + c, vl);
        vint32m1_t vbottom = __riscv_vle32_v_i32m1(src_bottom + c, vl);
        __riscv_vse32_v_i32m1(dst_top + c, vtop, vl);
        __riscv_vse32_v_i32m1(dst_bottom + c, vbottom, vl);
        c += (int)vl;
    }

    for (int r = 1; r < rows - 1; ++r) {
        const int *ps = src + r * src_stride;
        int *pd = dst + r * dst_stride;
        pd[0] = ps[0];
        pd[cols - 1] = ps[cols - 1];
    }

    for (int br = 1; br < rows - 1; br += tile) {
        int r_end = br + tile;
        if (r_end > rows - 1) {
            r_end = rows - 1;
        }

        for (int bc = 1; bc < cols - 1; bc += tile) {
            int c_end = bc + tile;
            if (c_end > cols - 1) {
                c_end = cols - 1;
            }

            for (int r = br; r < r_end; ++r) {
                const int *p0 = src + (r - 1) * src_stride;
                const int *p1 = src + r * src_stride;
                const int *p2 = src + (r + 1) * src_stride;
                int *pd = dst + r * dst_stride;

                int cc = bc;
                while (cc < c_end) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(c_end - cc));

                    vint32m1_t p0_l = __riscv_vle32_v_i32m1(p0 + cc - 1, vl);
                    vint32m1_t p0_m = __riscv_vle32_v_i32m1(p0 + cc, vl);
                    vint32m1_t p0_r = __riscv_vle32_v_i32m1(p0 + cc + 1, vl);
                    vint32m1_t p1_l = __riscv_vle32_v_i32m1(p1 + cc - 1, vl);
                    vint32m1_t p1_m = __riscv_vle32_v_i32m1(p1 + cc, vl);
                    vint32m1_t p1_r = __riscv_vle32_v_i32m1(p1 + cc + 1, vl);
                    vint32m1_t p2_l = __riscv_vle32_v_i32m1(p2 + cc - 1, vl);
                    vint32m1_t p2_m = __riscv_vle32_v_i32m1(p2 + cc, vl);
                    vint32m1_t p2_r = __riscv_vle32_v_i32m1(p2 + cc + 1, vl);

                    vint32m1_t row0 = __riscv_vadd_vv_i32m1(p0_l, p0_m, vl);
                    row0 = __riscv_vadd_vv_i32m1(row0, p0_r, vl);
                    vint32m1_t row1 = __riscv_vadd_vv_i32m1(p1_l, p1_m, vl);
                    row1 = __riscv_vadd_vv_i32m1(row1, p1_r, vl);
                    vint32m1_t row2 = __riscv_vadd_vv_i32m1(p2_l, p2_m, vl);
                    row2 = __riscv_vadd_vv_i32m1(row2, p2_r, vl);

                    vint32m1_t sum = __riscv_vadd_vv_i32m1(row0, row1, vl);
                    sum = __riscv_vadd_vv_i32m1(sum, row2, vl);

                    __riscv_vse32_v_i32m1(pd + cc, sum, vl);
                    cc += (int)vl;
                }
            }
        }
    }
}
