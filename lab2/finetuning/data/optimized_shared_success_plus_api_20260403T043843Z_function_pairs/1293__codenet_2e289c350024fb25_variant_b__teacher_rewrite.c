/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1293
 * Dataset record id: teacher::codenet_2e289c350024fb25_variant_b::grounded_direct_v1
 * sample_id: codenet_2e289c350024fb25_variant_b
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
long long propagate_windowed_dp(const int *grid, int rows, int cols, int max_step, long long *dp) {
    if (grid == 0 || dp == 0 || rows <= 0 || cols <= 0 || max_step <= 0) {
        return 0;
    }

    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) {
            long long acc = (long long)grid[i * cols + j];

            if (i == 0 && j == 0) {
                dp[0] = acc;
                continue;
            }

            int up_span = i < max_step ? i : max_step;
            for (int t = 1; t <= up_span; ++t) {
                acc += dp[(i - t) * cols + j];
            }

            int left_span = j < max_step ? j : max_step;
            for (int t = 1; t <= left_span; ++t) {
                acc += dp[i * cols + (j - t)];
            }

            dp[i * cols + j] = acc;
        }
    }

    return dp[(rows - 1) * cols + (cols - 1)];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long propagate_windowed_dp(const int *grid, int rows, int cols, int max_step, long long *dp)
{
    if (grid == 0 || dp == 0 || rows <= 0 || cols <= 0 || max_step <= 0) {
        return 0;
    }

    long long *vwin = (long long *)__builtin_alloca((size_t)cols * sizeof(long long));

    for (int c = 0; c < cols; ) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(cols - c));
        vint64m1_t vz = __riscv_vmv_v_x_i64m1(0, vl);
        __riscv_vse64_v_i64m1((int64_t *)(vwin + c), vz, vl);
        c += (int)vl;
    }

    for (int i = 0; i < rows; ++i) {
        int row_off = i * cols;
        long long left_sum = 0;

        for (int col = 0; col < cols; ) {
            size_t vl = __riscv_vsetvl_e32mf2((size_t)(cols - col));
            vint32mf2_t vgrid32 = __riscv_vle32_v_i32mf2((const int32_t *)(grid + row_off + col), vl);
            vint64m1_t vgrid64 = __riscv_vwadd_vx_i64m1(vgrid32, 0, vl);
            vint64m1_t vup = __riscv_vle64_v_i64m1((const int64_t *)(vwin + col), vl);
            vint64m1_t vbase = __riscv_vadd_vv_i64m1(vgrid64, vup, vl);
            __riscv_vse64_v_i64m1((int64_t *)(dp + row_off + col), vbase, vl);

            for (size_t k = 0; k < vl; ++k) {
                int jc = col + (int)k;
                int pos = row_off + jc;
                long long acc = dp[pos] + left_sum;
                dp[pos] = acc;
                left_sum += acc;
                if (jc >= max_step) {
                    left_sum -= dp[row_off + jc - max_step];
                }
            }

            col += (int)vl;
        }

        if (i >= max_step) {
            int old_off = (i - max_step) * cols;
            for (int c = 0; c < cols; ) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)(cols - c));
                vint64m1_t vprev = __riscv_vle64_v_i64m1((const int64_t *)(vwin + c), vl);
                vint64m1_t vcur = __riscv_vle64_v_i64m1((const int64_t *)(dp + row_off + c), vl);
                vint64m1_t vold = __riscv_vle64_v_i64m1((const int64_t *)(dp + old_off + c), vl);
                vint64m1_t vnext = __riscv_vsub_vv_i64m1(__riscv_vadd_vv_i64m1(vprev, vcur, vl), vold, vl);
                __riscv_vse64_v_i64m1((int64_t *)(vwin + c), vnext, vl);
                c += (int)vl;
            }
        } else {
            for (int c = 0; c < cols; ) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)(cols - c));
                vint64m1_t vprev = __riscv_vle64_v_i64m1((const int64_t *)(vwin + c), vl);
                vint64m1_t vcur = __riscv_vle64_v_i64m1((const int64_t *)(dp + row_off + c), vl);
                vint64m1_t vnext = __riscv_vadd_vv_i64m1(vprev, vcur, vl);
                __riscv_vse64_v_i64m1((int64_t *)(vwin + c), vnext, vl);
                c += (int)vl;
            }
        }
    }

    return dp[(rows - 1) * cols + (cols - 1)];
}
