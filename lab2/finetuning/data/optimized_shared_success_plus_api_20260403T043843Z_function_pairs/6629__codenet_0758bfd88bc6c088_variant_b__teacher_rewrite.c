/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6629
 * Dataset record id: teacher::codenet_0758bfd88bc6c088_variant_b::grounded_direct_v1
 * sample_id: codenet_0758bfd88bc6c088_variant_b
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
int mark_smooth_cells_2d(const int *grid, int rows, int cols, int grid_stride,
                         unsigned char *flags, int flags_stride, int bias) {
    int kept = 0;

    if (!grid || !flags || rows <= 0 || cols <= 0) {
        return 0;
    }
    if (grid_stride < cols || flags_stride < cols) {
        return 0;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            flags[r * flags_stride + c] = 1u;
        }
    }

    if (cols > 0) {
        flags[0] = 0u;
    }
    if (cols > 1) {
        flags[1] = 0u;
    }

    for (int c = 0; c < cols; ++c) {
        flags[c] = 0u;
        flags[(rows - 1) * flags_stride + c] = 0u;
    }
    for (int r = 0; r < rows; ++r) {
        flags[r * flags_stride] = 0u;
        flags[r * flags_stride + (cols - 1)] = 0u;
    }

    for (int r = 1; r < rows - 1; ++r) {
        for (int c = 1; c < cols - 1; ++c) {
            long long neighborhood_sum = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int base = (r + dr) * grid_stride + (c - 1);
                neighborhood_sum += (long long)grid[base];
                neighborhood_sum += (long long)grid[base + 1];
                neighborhood_sum += (long long)grid[base + 2];
            }

            long long center = (long long)grid[r * grid_stride + c];
            if (center * 9 + (long long)bias >= neighborhood_sum) {
                flags[r * flags_stride + c] = 1u;
                ++kept;
            } else {
                flags[r * flags_stride + c] = 0u;
            }
        }
    }

    return kept;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int mark_smooth_cells_2d(const int *grid, int rows, int cols, int grid_stride, unsigned char *flags, int flags_stride, int bias)
{
    int kept = 0;

    if (!grid || !flags || rows <= 0 || cols <= 0) {
        return 0;
    }
    if (grid_stride < cols || flags_stride < cols) {
        return 0;
    }

    for (int r = 0; r < rows; ++r) {
        unsigned char *frow = flags + r * flags_stride;
        for (int c = 0; c < cols; ++c) {
            frow[c] = 1u;
        }
    }

    if (cols > 0) {
        flags[0] = 0u;
    }
    if (cols > 1) {
        flags[1] = 0u;
    }

    for (int c = 0; c < cols; ++c) {
        flags[c] = 0u;
        flags[(rows - 1) * flags_stride + c] = 0u;
    }
    for (int r = 0; r < rows; ++r) {
        unsigned char *frow = flags + r * flags_stride;
        frow[0] = 0u;
        frow[cols - 1] = 0u;
    }

    if (rows <= 2 || cols <= 2) {
        return 0;
    }

    const int interior = cols - 2;
    size_t vl_init = __riscv_vsetvl_e64m2((size_t)interior);
    vint64m2_t vkept = __riscv_vmv_v_x_i64m2(0, vl_init);

    for (int r = 1; r < rows - 1; ++r) {
        const int *row_prev = grid + (r - 1) * grid_stride;
        const int *row_cur = grid + r * grid_stride;
        const int *row_next = grid + (r + 1) * grid_stride;
        unsigned char *frow = flags + r * flags_stride;

        int x = 0;
        while (x < interior) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(interior - x));

            vint32m1_t p0 = __riscv_vle32_v_i32m1((const int32_t *)(row_prev + x), vl);
            vint32m1_t p1 = __riscv_vle32_v_i32m1((const int32_t *)(row_prev + x + 1), vl);
            vint32m1_t p2 = __riscv_vle32_v_i32m1((const int32_t *)(row_prev + x + 2), vl);
            vint32m1_t c0 = __riscv_vle32_v_i32m1((const int32_t *)(row_cur + x), vl);
            vint32m1_t c1 = __riscv_vle32_v_i32m1((const int32_t *)(row_cur + x + 1), vl);
            vint32m1_t c2 = __riscv_vle32_v_i32m1((const int32_t *)(row_cur + x + 2), vl);
            vint32m1_t n0 = __riscv_vle32_v_i32m1((const int32_t *)(row_next + x), vl);
            vint32m1_t n1 = __riscv_vle32_v_i32m1((const int32_t *)(row_next + x + 1), vl);
            vint32m1_t n2 = __riscv_vle32_v_i32m1((const int32_t *)(row_next + x + 2), vl);

            vint64m2_t sum = __riscv_vwadd_vx_i64m2(p0, 0, vl);
            sum = __riscv_vadd_vv_i64m2(sum, __riscv_vwadd_vx_i64m2(p1, 0, vl), vl);
            sum = __riscv_vadd_vv_i64m2(sum, __riscv_vwadd_vx_i64m2(p2, 0, vl), vl);
            sum = __riscv_vadd_vv_i64m2(sum, __riscv_vwadd_vx_i64m2(c0, 0, vl), vl);
            sum = __riscv_vadd_vv_i64m2(sum, __riscv_vwadd_vx_i64m2(c1, 0, vl), vl);
            sum = __riscv_vadd_vv_i64m2(sum, __riscv_vwadd_vx_i64m2(c2, 0, vl), vl);
            sum = __riscv_vadd_vv_i64m2(sum, __riscv_vwadd_vx_i64m2(n0, 0, vl), vl);
            sum = __riscv_vadd_vv_i64m2(sum, __riscv_vwadd_vx_i64m2(n1, 0, vl), vl);
            sum = __riscv_vadd_vv_i64m2(sum, __riscv_vwadd_vx_i64m2(n2, 0, vl), vl);

            vint64m2_t center = __riscv_vwadd_vx_i64m2(c1, 0, vl);
            vint64m2_t center9 = __riscv_vadd_vv_i64m2(__riscv_vsll_vx_i64m2(center, 3, vl), center, vl);
            vint64m2_t expr = __riscv_vadd_vx_i64m2(center9, (long long)bias, vl);

            vbool32_t msmooth = __riscv_vmsle_vv_i64m2_b32(sum, expr, vl);

            vuint8mf4_t vone8 = __riscv_vmv_v_x_u8mf4(1, vl);
            vuint8mf4_t vzero8 = __riscv_vmv_v_x_u8mf4(0, vl);
            vuint8mf4_t vout8 = __riscv_vmerge_vvm_u8mf4(vone8, vzero8, msmooth, vl);
            __riscv_vse8_v_u8mf4((uint8_t *)(frow + 1 + x), vout8, vl);

            vint32m1_t vone32 = __riscv_vmv_v_x_i32m1(1, vl);
            vint32m1_t vzero32 = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t vkeep32 = __riscv_vmerge_vvm_i32m1(vone32, vzero32, msmooth, vl);
            vkept = __riscv_vadd_vv_i64m2(vkept, __riscv_vwadd_vx_i64m2(vkeep32, 0, vl), vl);

            x += (int)vl;
        }
    }

    int64_t kept_buf[vl_init];
    __riscv_vse64_v_i64m2(kept_buf, vkept, vl_init);
    long long kept_scalar = 0;
    for (size_t lane = 0; lane < vl_init; ++lane) {
        kept_scalar += kept_buf[lane];
    }
    kept = (int)kept_scalar;

    return kept;
}
