/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0418
 * Dataset record id: teacher::codenet_096e260d01709df4_variant_b::grounded_direct_v1
 * sample_id: codenet_096e260d01709df4_variant_b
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
void neighborhood_block_sum(const int *src, int *dst, int rows, int cols, int radius, int *prefix) {
    int stride = cols + 1;

    for (int c = 0; c < stride; ++c) {
        prefix[c] = 0;
    }

    for (int r = 1; r <= rows; ++r) {
        const int *row_ptr = src + (r - 1) * cols;
        int row_acc = 0;
        prefix[r * stride] = 0;

        for (int c = 1; c <= cols; ++c) {
            row_acc += row_ptr[c - 1];
            prefix[r * stride + c] = prefix[(r - 1) * stride + c] + row_acc;
        }
    }

    for (int r = 0; r < rows; ++r) {
        int r0 = r - radius;
        int r1 = r + radius;
        if (r0 < 0) r0 = 0;
        if (r1 >= rows) r1 = rows - 1;

        for (int c = 0; c < cols; ++c) {
            int c0 = c - radius;
            int c1 = c + radius;
            if (c0 < 0) c0 = 0;
            if (c1 >= cols) c1 = cols - 1;

            int a = prefix[r0 * stride + c0];
            int b = prefix[r0 * stride + (c1 + 1)];
            int d = prefix[(r1 + 1) * stride + c0];
            int e = prefix[(r1 + 1) * stride + (c1 + 1)];

            dst[r * cols + c] = e - b - d + a;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void neighborhood_block_sum(const int *src, int *dst, int rows, int cols, int radius, int *prefix)
{
    int stride = cols + 1;

    {
        int c = 0;
        while (c < stride) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(stride - c));
            vint32m1_t z = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1((int32_t *)(prefix + c), z, vl);
            c += (int)vl;
        }
    }

    for (int r = 1; r <= rows; ++r) {
        const int *row_ptr = src + (r - 1) * cols;
        int row_acc = 0;
        prefix[r * stride] = 0;

        for (int c = 1; c <= cols; ++c) {
            row_acc += row_ptr[c - 1];
            prefix[r * stride + c] = prefix[(r - 1) * stride + c] + row_acc;
        }
    }

    for (int r = 0; r < rows; ++r) {
        int r0 = r - radius;
        int r1 = r + radius;
        if (r0 < 0) r0 = 0;
        if (r1 >= rows) r1 = rows - 1;

        const int32_t *top = (const int32_t *)(prefix + r0 * stride);
        const int32_t *bot = (const int32_t *)(prefix + (r1 + 1) * stride);
        int32_t *out = (int32_t *)(dst + r * cols);

        if (radius < 0 || cols <= 0) {
            for (int c = 0; c < cols; ++c) {
                int c0 = c - radius;
                int c1 = c + radius;
                if (c0 < 0) c0 = 0;
                if (c1 >= cols) c1 = cols - 1;

                int a = prefix[r0 * stride + c0];
                int b = prefix[r0 * stride + (c1 + 1)];
                int d = prefix[(r1 + 1) * stride + c0];
                int e = prefix[(r1 + 1) * stride + (c1 + 1)];
                out[c] = e - b - d + a;
            }
            continue;
        }

        int mid_start = radius;
        if (mid_start < 0) mid_start = 0;
        if (mid_start > cols) mid_start = cols;

        int mid_end = cols - radius;
        if (mid_end < mid_start) mid_end = mid_start;
        if (mid_end > cols) mid_end = cols;

        for (int c = 0; c < mid_start; ++c) {
            int c0 = c - radius;
            int c1 = c + radius;
            if (c0 < 0) c0 = 0;
            if (c1 >= cols) c1 = cols - 1;

            int a = top[c0];
            int b = top[c1 + 1];
            int d = bot[c0];
            int e = bot[c1 + 1];
            out[c] = e - b - d + a;
        }

        int c = mid_start;
        while (c < mid_end) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(mid_end - c));

            const int32_t *pa = top + (c - radius);
            const int32_t *pb = top + (c + radius + 1);
            const int32_t *pd = bot + (c - radius);
            const int32_t *pe = bot + (c + radius + 1);

            vint32m1_t va = __riscv_vle32_v_i32m1(pa, vl);
            vint32m1_t vb = __riscv_vle32_v_i32m1(pb, vl);
            vint32m1_t vd = __riscv_vle32_v_i32m1(pd, vl);
            vint32m1_t ve = __riscv_vle32_v_i32m1(pe, vl);

            vint32m1_t vout = __riscv_vsub_vv_i32m1(ve, vb, vl);
            vout = __riscv_vsub_vv_i32m1(vout, vd, vl);
            vout = __riscv_vadd_vv_i32m1(vout, va, vl);
            __riscv_vse32_v_i32m1(out + c, vout, vl);

            c += (int)vl;
        }

        for (int cc = mid_end; cc < cols; ++cc) {
            int c0 = cc - radius;
            int c1 = cc + radius;
            if (c0 < 0) c0 = 0;
            if (c1 >= cols) c1 = cols - 1;

            int a = top[c0];
            int b = top[c1 + 1];
            int d = bot[c0];
            int e = bot[c1 + 1];
            out[cc] = e - b - d + a;
        }
    }
}
