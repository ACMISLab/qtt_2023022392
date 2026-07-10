/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2417
 * Dataset record id: teacher::codenet_57989b635f5770f7_variant_b::grounded_direct_v1
 * sample_id: codenet_57989b635f5770f7_variant_b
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
int matrix_neighborhood_monotone(const int *grid, int rows, int cols, int stride) {
    if (grid == 0 || rows < 3 || cols < 3 || stride < cols) {
        return 0;
    }

    for (int r = 1; r < rows - 1; ++r) {
        const int *up = grid + (r - 1) * stride;
        const int *mid = grid + r * stride;
        const int *down = grid + (r + 1) * stride;

        long long prev = (long long)up[0] + up[1] + up[2]
                       + mid[0] + mid[1] + mid[2]
                       + down[0] + down[1] + down[2];

        for (int c = 2; c < cols - 1; ++c) {
            long long curr = (long long)up[c - 1] + up[c] + up[c + 1]
                           + mid[c - 1] + mid[c] + mid[c + 1]
                           + down[c - 1] + down[c] + down[c + 1];
            if (curr < prev) {
                return 0;
            }
            prev = curr;
        }
    }

    for (int c = 1; c < cols - 1; ++c) {
        long long prev = (long long)grid[c - 1] + grid[c] + grid[c + 1]
                       + grid[stride + c - 1] + grid[stride + c] + grid[stride + c + 1]
                       + grid[2 * stride + c - 1] + grid[2 * stride + c] + grid[2 * stride + c + 1];

        for (int r = 2; r < rows - 1; ++r) {
            const int *up = grid + (r - 1) * stride;
            const int *mid = grid + r * stride;
            const int *down = grid + (r + 1) * stride;

            long long curr = (long long)up[c - 1] + up[c] + up[c + 1]
                           + mid[c - 1] + mid[c] + mid[c + 1]
                           + down[c - 1] + down[c] + down[c + 1];
            if (curr < prev) {
                return 0;
            }
            prev = curr;
        }
    }

    return 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int matrix_neighborhood_monotone(const int *grid, int rows, int cols, int stride)
{
    if (grid == 0 || rows < 3 || cols < 3 || stride < cols) {
        return 0;
    }

    for (int r = 1; r < rows - 1; ++r) {
        const int *up = grid + (r - 1) * stride;
        const int *mid = grid + r * stride;
        const int *down = grid + (r + 1) * stride;

        long long prev = (long long)up[0] + (long long)up[1] + (long long)up[2]
                       + (long long)mid[0] + (long long)mid[1] + (long long)mid[2]
                       + (long long)down[0] + (long long)down[1] + (long long)down[2];

        for (int c = 2; c < cols - 1; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - c));

            vint32m1_t up_l = __riscv_vle32_v_i32m1(up + c - 1, vl);
            vint32m1_t up_m = __riscv_vle32_v_i32m1(up + c, vl);
            vint32m1_t up_r = __riscv_vle32_v_i32m1(up + c + 1, vl);
            vint32m1_t mid_l = __riscv_vle32_v_i32m1(mid + c - 1, vl);
            vint32m1_t mid_m = __riscv_vle32_v_i32m1(mid + c, vl);
            vint32m1_t mid_r = __riscv_vle32_v_i32m1(mid + c + 1, vl);
            vint32m1_t down_l = __riscv_vle32_v_i32m1(down + c - 1, vl);
            vint32m1_t down_m = __riscv_vle32_v_i32m1(down + c, vl);
            vint32m1_t down_r = __riscv_vle32_v_i32m1(down + c + 1, vl);

            vint64m2_t sum = __riscv_vsext_vf2_i64m2(up_l, vl);
            sum = __riscv_vadd_vv_i64m2(sum, __riscv_vsext_vf2_i64m2(up_m, vl), vl);
            sum = __riscv_vadd_vv_i64m2(sum, __riscv_vsext_vf2_i64m2(up_r, vl), vl);
            sum = __riscv_vadd_vv_i64m2(sum, __riscv_vsext_vf2_i64m2(mid_l, vl), vl);
            sum = __riscv_vadd_vv_i64m2(sum, __riscv_vsext_vf2_i64m2(mid_m, vl), vl);
            sum = __riscv_vadd_vv_i64m2(sum, __riscv_vsext_vf2_i64m2(mid_r, vl), vl);
            sum = __riscv_vadd_vv_i64m2(sum, __riscv_vsext_vf2_i64m2(down_l, vl), vl);
            sum = __riscv_vadd_vv_i64m2(sum, __riscv_vsext_vf2_i64m2(down_m, vl), vl);
            sum = __riscv_vadd_vv_i64m2(sum, __riscv_vsext_vf2_i64m2(down_r, vl), vl);

            vint64m2_t prev_v = __riscv_vslide1up_vx_i64m2(sum, prev, vl);
            vbool32_t m_ok = __riscv_vmsge_vv_i64m2_b32(sum, prev_v, vl);
            if (__riscv_vcpop_m_b32(__riscv_vmnot_m_b32(m_ok, vl), vl) != 0) {
                return 0;
            }
            prev = __riscv_vmv_x_s_i64m2_i64(__riscv_vslidedown_vx_i64m2(sum, vl - 1, vl));

            c += (int)vl;
        }
    }

    {
        ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

        for (int c = 1; c < cols - 1; ++c) {
            long long prev = (long long)grid[c - 1] + (long long)grid[c] + (long long)grid[c + 1]
                           + (long long)grid[stride + c - 1] + (long long)grid[stride + c] + (long long)grid[stride + c + 1]
                           + (long long)grid[2 * stride + c - 1] + (long long)grid[2 * stride + c] + (long long)grid[2 * stride + c + 1];

            for (int r = 2; r < rows - 1; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(rows - 1 - r));

                const int *up_base = grid + (r - 1) * stride + (c - 1);
                const int *mid_base = grid + r * stride + (c - 1);
                const int *down_base = grid + (r + 1) * stride + (c - 1);

                vint32m1_t up_l = __riscv_vlse32_v_i32m1(up_base, byte_stride, vl);
                vint32m1_t up_m = __riscv_vlse32_v_i32m1(up_base + 1, byte_stride, vl);
                vint32m1_t up_r = __riscv_vlse32_v_i32m1(up_base + 2, byte_stride, vl);
                vint32m1_t mid_l = __riscv_vlse32_v_i32m1(mid_base, byte_stride, vl);
                vint32m1_t mid_m = __riscv_vlse32_v_i32m1(mid_base + 1, byte_stride, vl);
                vint32m1_t mid_r = __riscv_vlse32_v_i32m1(mid_base + 2, byte_stride, vl);
                vint32m1_t down_l = __riscv_vlse32_v_i32m1(down_base, byte_stride, vl);
                vint32m1_t down_m = __riscv_vlse32_v_i32m1(down_base + 1, byte_stride, vl);
                vint32m1_t down_r = __riscv_vlse32_v_i32m1(down_base + 2, byte_stride, vl);

                vint64m2_t sum = __riscv_vsext_vf2_i64m2(up_l, vl);
                sum = __riscv_vadd_vv_i64m2(sum, __riscv_vsext_vf2_i64m2(up_m, vl), vl);
                sum = __riscv_vadd_vv_i64m2(sum, __riscv_vsext_vf2_i64m2(up_r, vl), vl);
                sum = __riscv_vadd_vv_i64m2(sum, __riscv_vsext_vf2_i64m2(mid_l, vl), vl);
                sum = __riscv_vadd_vv_i64m2(sum, __riscv_vsext_vf2_i64m2(mid_m, vl), vl);
                sum = __riscv_vadd_vv_i64m2(sum, __riscv_vsext_vf2_i64m2(mid_r, vl), vl);
                sum = __riscv_vadd_vv_i64m2(sum, __riscv_vsext_vf2_i64m2(down_l, vl), vl);
                sum = __riscv_vadd_vv_i64m2(sum, __riscv_vsext_vf2_i64m2(down_m, vl), vl);
                sum = __riscv_vadd_vv_i64m2(sum, __riscv_vsext_vf2_i64m2(down_r, vl), vl);

                vint64m2_t prev_v = __riscv_vslide1up_vx_i64m2(sum, prev, vl);
                vbool32_t m_ok = __riscv_vmsge_vv_i64m2_b32(sum, prev_v, vl);
                if (__riscv_vcpop_m_b32(__riscv_vmnot_m_b32(m_ok, vl), vl) != 0) {
                    return 0;
                }
                prev = __riscv_vmv_x_s_i64m2_i64(__riscv_vslidedown_vx_i64m2(sum, vl - 1, vl));

                r += (int)vl;
            }
        }
    }

    return 1;
}
