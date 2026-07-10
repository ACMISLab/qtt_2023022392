/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1621
 * Dataset record id: teacher::codenet_39dcadc11f442f6d_variant_b::grounded_direct_v1
 * sample_id: codenet_39dcadc11f442f6d_variant_b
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
int accumulate_binary_walk_neighborhood(int rows, int cols, int max_depth, const int src[rows][cols], long long dst[rows][cols]) {
    if (rows <= 0 || cols <= 0 || max_depth <= 0) {
        return 0;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            dst[r][c] = 0;
        }
    }

    int depth = max_depth;
    if (depth > 20) {
        depth = 20;
    }

    int combinations = 1 << depth;
    for (int mask = 0; mask < combinations; ++mask) {
        int base_r = mask % rows;
        int base_c = (mask / rows) % cols;
        int r = base_r;
        int c = base_c;
        long long acc = 0;

        for (int d = 0; d < depth; ++d) {
            int bit = (mask >> d) & 1;
            if (bit == 0) {
                c = (c + 1 < cols) ? (c + 1) : 0;
            } else {
                r = (r + 1 < rows) ? (r + 1) : 0;
            }

            int up = (r == 0) ? (rows - 1) : (r - 1);
            int left = (c == 0) ? (cols - 1) : (c - 1);

            acc += (long long)src[r][c] + src[up][c] + src[r][left];
        }

        dst[base_r][base_c] += acc;
    }

    return combinations;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int accumulate_binary_walk_neighborhood(int rows, int cols, int max_depth, const int src[rows][cols], long long dst[rows][cols])
{
    if (rows <= 0 || cols <= 0 || max_depth <= 0) {
        return 0;
    }

    for (int r = 0; r < rows; ++r) {
        int64_t *drow = (int64_t *)dst[r];
        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(cols - c));
            vint64m1_t vz = __riscv_vmv_v_x_i64m1((int64_t)0, vl);
            __riscv_vse64_v_i64m1(drow + c, vz, vl);
            c += (int)vl;
        }
    }

    int depth = max_depth;
    if (depth > 20) {
        depth = 20;
    }

    int combinations = 1 << depth;

    int base_r = 0;
    int base_c = 0;
    for (int mask = 0; mask < combinations; ++mask) {
        int r = base_r;
        int c = base_c;
        long long acc = 0;

        for (int d = 0; d < depth; ++d) {
            int bit = (mask >> d) & 1;
            if (bit == 0) {
                c = (c + 1 < cols) ? (c + 1) : 0;
            } else {
                r = (r + 1 < rows) ? (r + 1) : 0;
            }

            int up = (r == 0) ? (rows - 1) : (r - 1);
            int left = (c == 0) ? (cols - 1) : (c - 1);

            acc += (long long)src[r][c] + src[up][c] + src[r][left];
        }

        dst[base_r][base_c] += acc;

        base_r += 1;
        if (base_r == rows) {
            base_r = 0;
            base_c += 1;
            if (base_c == cols) base_c = 0;
        }
    }

    return combinations;
}
