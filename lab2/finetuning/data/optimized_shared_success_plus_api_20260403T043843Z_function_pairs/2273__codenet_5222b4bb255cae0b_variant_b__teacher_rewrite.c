/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2273
 * Dataset record id: teacher::codenet_5222b4bb255cae0b_variant_b::grounded_direct_v1
 * sample_id: codenet_5222b4bb255cae0b_variant_b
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
void mirror_stencil2d(int rows, int cols, const int src[rows][cols], int dst[rows][cols]) {
    int r, c;
    for (r = 0; r < rows; ++r) {
        for (c = 0; c < cols; ++c) {
            int mc = cols - 1 - c;
            int acc = src[r][mc];
            int count = 1;

            if (r > 0) {
                acc += src[r - 1][mc];
                ++count;
            }
            if (r + 1 < rows) {
                acc += src[r + 1][mc];
                ++count;
            }
            if (mc > 0) {
                acc += src[r][mc - 1];
                ++count;
            }
            if (mc + 1 < cols) {
                acc += src[r][mc + 1];
                ++count;
            }

            dst[r][c] = acc / count;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void mirror_stencil2d(int rows, int cols, const int src[rows][cols], int dst[rows][cols]) {
    if (rows <= 0 || cols <= 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        int row_count_base = 1 + (r > 0) + (r + 1 < rows);
        int edge_div = row_count_base + 1;

        if (cols == 1) {
            int acc = src[r][0];
            if (r > 0) acc += src[r - 1][0];
            if (r + 1 < rows) acc += src[r + 1][0];
            dst[r][0] = acc / row_count_base;
            continue;
        }

        {
            int acc = src[r][0];
            if (r > 0) acc += src[r - 1][0];
            if (r + 1 < rows) acc += src[r + 1][0];
            acc += src[r][1];
            dst[r][cols - 1] = acc / edge_div;
        }

        {
            int mc = cols - 1;
            int acc = src[r][mc];
            if (r > 0) acc += src[r - 1][mc];
            if (r + 1 < rows) acc += src[r + 1][mc];
            acc += src[r][mc - 1];
            dst[r][0] = acc / edge_div;
        }

        if (cols <= 2) {
            continue;
        }

        const int mid_div = row_count_base + 2;
        const ptrdiff_t neg_stride = -(ptrdiff_t)sizeof(int32_t);

        for (int mc = 1; mc < cols - 1; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - mc));

            const int32_t *p_center = (const int32_t *)&src[r][mc];
            const int32_t *p_left = (const int32_t *)&src[r][mc - 1];
            const int32_t *p_right = (const int32_t *)&src[r][mc + 1];

            vint32m1_t v_center = __riscv_vle32_v_i32m1(p_center, vl);
            vint32m1_t v_left = __riscv_vle32_v_i32m1(p_left, vl);
            vint32m1_t v_right = __riscv_vle32_v_i32m1(p_right, vl);

            vint32m1_t v_acc = __riscv_vadd_vv_i32m1(v_center, v_left, vl);
            v_acc = __riscv_vadd_vv_i32m1(v_acc, v_right, vl);

            if (r > 0) {
                const int32_t *p_up = (const int32_t *)&src[r - 1][mc];
                vint32m1_t v_up = __riscv_vle32_v_i32m1(p_up, vl);
                v_acc = __riscv_vadd_vv_i32m1(v_acc, v_up, vl);
            }

            if (r + 1 < rows) {
                const int32_t *p_down = (const int32_t *)&src[r + 1][mc];
                vint32m1_t v_down = __riscv_vle32_v_i32m1(p_down, vl);
                v_acc = __riscv_vadd_vv_i32m1(v_acc, v_down, vl);
            }

            vint32m1_t v_out = __riscv_vdiv_vx_i32m1(v_acc, mid_div, vl);
            int out_base = cols - 1 - mc;
            __riscv_vsse32_v_i32m1((int32_t *)&dst[r][out_base], neg_stride, v_out, vl);
            mc += (int)vl;
        }
    }
}
