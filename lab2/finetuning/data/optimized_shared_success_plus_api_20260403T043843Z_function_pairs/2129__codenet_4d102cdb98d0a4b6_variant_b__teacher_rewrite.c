/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2129
 * Dataset record id: teacher::codenet_4d102cdb98d0a4b6_variant_b::grounded_direct_v1
 * sample_id: codenet_4d102cdb98d0a4b6_variant_b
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
int build_neighborhood_mask_prefix(const int *grid, int rows, int cols, int radius, int threshold, int *mask_prefix) {
    if (grid == 0 || mask_prefix == 0 || rows <= 0 || cols <= 0 || radius < 0) {
        return 0;
    }

    int n = rows * cols;
    if (n <= 0) {
        return 0;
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

            int sum = 0;
            for (int rr = r0; rr <= r1; ++rr) {
                int base = rr * cols;
                for (int cc = c0; cc <= c1; ++cc) {
                    sum += grid[base + cc];
                }
            }

            int idx = r * cols + c;
            mask_prefix[idx] = (sum >= threshold) ? 1 : 0;
        }
    }

    if (n > 0) mask_prefix[0] = 0;
    if (n > 1) mask_prefix[1] = 0;

    for (int i = 2; i < n; ++i) {
        if (mask_prefix[i] == 0) {
            continue;
        }
        for (int j = i + i; j < n; j += i) {
            mask_prefix[j] = 0;
        }
    }

    for (int i = 1; i < n; ++i) {
        mask_prefix[i] += mask_prefix[i - 1];
    }

    return mask_prefix[n - 1];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_neighborhood_mask_prefix(const int *grid, int rows, int cols, int radius, int threshold, int *mask_prefix)
{
    if (grid == 0 || mask_prefix == 0 || rows <= 0 || cols <= 0 || radius < 0) {
        return 0;
    }

    int n = rows * cols;
    if (n <= 0) {
        return 0;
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

            int span0 = c1 - c0 + 1;
            size_t vlmax = __riscv_vsetvl_e32m1((size_t)span0);
            vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);

            for (int rr = r0; rr <= r1; ++rr) {
                int span = span0;
                int base = rr * cols + c0;
                while (span > 0) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)span);
                    vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(grid + base), vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, v, vl);
                    base += (int)vl;
                    span -= (int)vl;
                }
            }

            __riscv_vsetvl_e32m1(vlmax);
            vint32m1_t acc0 = __riscv_vmv_v_x_i32m1(0, vlmax);
            vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vsum, acc0, vlmax);
            int32_t sum = 0;
            __riscv_vse32_v_i32m1(&sum, red, 1);

            int idx = r * cols + c;
            mask_prefix[idx] = (sum >= threshold) ? 1 : 0;
        }
    }

    if (n > 0) mask_prefix[0] = 0;
    if (n > 1) mask_prefix[1] = 0;

    for (int i = 2; i < n; ++i) {
        if (mask_prefix[i] == 0) {
            continue;
        }
        for (int j = i + i; j < n; j += i) {
            mask_prefix[j] = 0;
        }
    }

    for (int i = 1; i < n; ++i) {
        mask_prefix[i] += mask_prefix[i - 1];
    }

    return mask_prefix[n - 1];
}
