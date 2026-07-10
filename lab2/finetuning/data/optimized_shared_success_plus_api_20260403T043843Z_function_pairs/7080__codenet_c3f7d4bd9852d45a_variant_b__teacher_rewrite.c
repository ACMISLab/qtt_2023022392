/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7080
 * Dataset record id: teacher::codenet_c3f7d4bd9852d45a_variant_b::grounded_direct_v1
 * sample_id: codenet_c3f7d4bd9852d45a_variant_b
 * split: val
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
void compute_local_prime_density(const int *isprime, int rows, int cols, int radius, int *prefix, int *density)
{
    if (!isprime || !prefix || !density || rows <= 0 || cols <= 0) {
        return;
    }
    if (radius < 0) {
        radius = 0;
    }

    int stride = cols + 1;
    for (int c = 0; c <= cols; ++c) {
        prefix[c] = 0;
    }

    for (int r = 0; r < rows; ++r) {
        prefix[(r + 1) * stride] = 0;
        int row_sum = 0;
        for (int c = 0; c < cols; ++c) {
            row_sum += (isprime[r * cols + c] != 0);
            prefix[(r + 1) * stride + (c + 1)] = prefix[r * stride + (c + 1)] + row_sum;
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

            int br = (r1 + 1) * stride + (c1 + 1);
            int tr = r0 * stride + (c1 + 1);
            int bl = (r1 + 1) * stride + c0;
            int tl = r0 * stride + c0;

            density[r * cols + c] = prefix[br] - prefix[tr] - prefix[bl] + prefix[tl];
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void compute_local_prime_density(const int *isprime, int rows, int cols, int radius, int *prefix, int *density)
{
    if (!isprime || !prefix || !density || rows <= 0 || cols <= 0) {
        return;
    }
    if (radius < 0) {
        radius = 0;
    }

    int stride = cols + 1;
    for (int c = 0; c <= cols; ++c) {
        prefix[c] = 0;
    }

    for (int r = 0; r < rows; ++r) {
        prefix[(r + 1) * stride] = 0;
        int row_sum = 0;
        for (int c = 0; c < cols; ++c) {
            row_sum += (isprime[r * cols + c] != 0);
            prefix[(r + 1) * stride + (c + 1)] = prefix[r * stride + (c + 1)] + row_sum;
        }
    }

    for (int r = 0; r < rows; ++r) {
        int r0 = r - radius;
        int r1 = r + radius;
        if (r0 < 0) r0 = 0;
        if (r1 >= rows) r1 = rows - 1;

        int top_base = r0 * stride;
        int bottom_base = (r1 + 1) * stride;

        int interior_start = radius;
        int interior_end = cols - radius;
        if (interior_start < 0) interior_start = 0;
        if (interior_start > cols) interior_start = cols;
        if (interior_end < 0) interior_end = 0;
        if (interior_end > cols) interior_end = cols;
        if (interior_end < interior_start) interior_end = interior_start;

        for (int c = 0; c < interior_start; ++c) {
            int c0 = c - radius;
            int c1 = c + radius;
            if (c0 < 0) c0 = 0;
            if (c1 >= cols) c1 = cols - 1;

            int br = bottom_base + (c1 + 1);
            int tr = top_base + (c1 + 1);
            int bl = bottom_base + c0;
            int tl = top_base + c0;
            density[r * cols + c] = prefix[br] - prefix[tr] - prefix[bl] + prefix[tl];
        }

        for (int c = interior_start; c < interior_end;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(interior_end - c));

            const int *br_ptr = prefix + bottom_base + (c + radius + 1);
            const int *tr_ptr = prefix + top_base + (c + radius + 1);
            const int *bl_ptr = prefix + bottom_base + (c - radius);
            const int *tl_ptr = prefix + top_base + (c - radius);

            vint32m1_t vbr = __riscv_vle32_v_i32m1(br_ptr, vl);
            vint32m1_t vtr = __riscv_vle32_v_i32m1(tr_ptr, vl);
            vint32m1_t vbl = __riscv_vle32_v_i32m1(bl_ptr, vl);
            vint32m1_t vtl = __riscv_vle32_v_i32m1(tl_ptr, vl);

            vint32m1_t vpos = __riscv_vadd_vv_i32m1(vbr, vtl, vl);
            vint32m1_t vneg = __riscv_vadd_vv_i32m1(vtr, vbl, vl);
            vint32m1_t vout = __riscv_vsub_vv_i32m1(vpos, vneg, vl);
            __riscv_vse32_v_i32m1(density + r * cols + c, vout, vl);

            c += (int)vl;
        }

        for (int c = interior_end; c < cols; ++c) {
            int c0 = c - radius;
            int c1 = c + radius;
            if (c0 < 0) c0 = 0;
            if (c1 >= cols) c1 = cols - 1;

            int br = bottom_base + (c1 + 1);
            int tr = top_base + (c1 + 1);
            int bl = bottom_base + c0;
            int tl = top_base + c0;
            density[r * cols + c] = prefix[br] - prefix[tr] - prefix[bl] + prefix[tl];
        }
    }
}
