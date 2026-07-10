/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0427
 * Dataset record id: teacher::codenet_09d3fa961f65bce8_variant_b::grounded_direct_v1
 * sample_id: codenet_09d3fa961f65bce8_variant_b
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
long long accumulate_tiled_neighborhood(const int *matrix, int rows, int cols, int d) {
    if (matrix == 0 || rows <= 2 || cols <= 2 || d <= 0) {
        return 0;
    }

    long long sum = 0;
    for (int r = d; r <= rows - d - 1; r += d) {
        for (int c = d; c <= cols - d - 1; c += d) {
            int base = r * cols + c;
            int neighborhood =
                matrix[base] * 4 +
                matrix[base - 1] +
                matrix[base + 1] +
                matrix[base - cols] +
                matrix[base + cols];
            sum += (long long)d * neighborhood;
        }
    }

    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long accumulate_tiled_neighborhood(const int *matrix, int rows, int cols, int d)
{
    if (matrix == 0 || rows <= 2 || cols <= 2 || d <= 0) {
        return 0;
    }

    long long sum = 0;
    const int r_end = rows - d - 1;
    const int c_end = cols - d - 1;
    const ptrdiff_t stride_bytes = (ptrdiff_t)d * (ptrdiff_t)sizeof(int);

    for (int r = d; r <= r_end; r += d) {
        const int *row = matrix + r * cols;
        const int *row_up = row - cols;
        const int *row_down = row + cols;

        int c = d;
        while (c <= c_end) {
            size_t remaining = (size_t)(((c_end - c) / d) + 1);
            size_t vl = __riscv_vsetvl_e32mf2(remaining);

            const int *p = row + c;
            vint32mf2_t vcenter =
                __riscv_vlse32_v_i32mf2((const int32_t *)p, stride_bytes, vl);
            vint32mf2_t vleft =
                __riscv_vlse32_v_i32mf2((const int32_t *)(p - 1), stride_bytes, vl);
            vint32mf2_t vright =
                __riscv_vlse32_v_i32mf2((const int32_t *)(p + 1), stride_bytes, vl);
            vint32mf2_t vup =
                __riscv_vlse32_v_i32mf2((const int32_t *)(row_up + c), stride_bytes, vl);
            vint32mf2_t vdown =
                __riscv_vlse32_v_i32mf2((const int32_t *)(row_down + c), stride_bytes, vl);

            vint32mf2_t vneigh = __riscv_vmul_vx_i32mf2(vcenter, 4, vl);
            vneigh = __riscv_vadd_vv_i32mf2(vneigh, vleft, vl);
            vneigh = __riscv_vadd_vv_i32mf2(vneigh, vright, vl);
            vneigh = __riscv_vadd_vv_i32mf2(vneigh, vup, vl);
            vneigh = __riscv_vadd_vv_i32mf2(vneigh, vdown, vl);

            vint64m1_t vscaled = __riscv_vsext_vf2_i64m1(vneigh, vl);
            vscaled = __riscv_vmul_vx_i64m1(vscaled, (int64_t)d, vl);

            vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vl);
            vint64m1_t vreduced = __riscv_vredsum_vs_i64m1_i64m1(vscaled, vzero, vl);

            int64_t chunk_sum = 0;
            __riscv_vse64_v_i64m1(&chunk_sum, vreduced, 1);
            sum += (long long)chunk_sum;

            c += (int)(vl * (size_t)d);
        }
    }

    return sum;
}
