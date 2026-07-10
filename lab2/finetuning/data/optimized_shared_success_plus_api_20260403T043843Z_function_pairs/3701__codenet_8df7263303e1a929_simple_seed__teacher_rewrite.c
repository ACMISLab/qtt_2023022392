/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3701
 * Dataset record id: teacher::codenet_8df7263303e1a929_simple_seed::grounded_direct_v1
 * sample_id: codenet_8df7263303e1a929_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
void fall_column(long long *restrict mp, int h, int width, int x) {
    for (int ii = h - 1; ii >= 1; --ii) {
        for (int jj = 0; jj < ii; ++jj) {
            int top_idx = jj * width + x;
            int bottom_idx = (jj + 1) * width + x;
            long long top = mp[top_idx];
            long long bottom = mp[bottom_idx];
            int do_swap = (bottom == -1 && top != -1);
            mp[top_idx] = do_swap ? bottom : top;
            mp[bottom_idx] = do_swap ? top : bottom;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void fall_column(long long *restrict mp, int h, int width, int x)
{
    if (h <= 1) {
        return;
    }

    int64_t out_buf[h];

    size_t fill = 0;
    while (fill < (size_t)h) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)h - fill);
        vint64m1_t vneg1 = __riscv_vmv_v_x_i64m1((int64_t)-1, vl);
        __riscv_vse64_v_i64m1(out_buf + fill, vneg1, vl);
        fill += vl;
    }

    int write = h - 1;
    for (int y = h - 1; y >= 0; --y) {
        long long v = mp[y * width + x];
        if (v != -1LL) {
            out_buf[write--] = (int64_t)v;
        }
    }

    ptrdiff_t byte_stride = (ptrdiff_t)((int64_t)width * (int64_t)sizeof(long long));
    int y = 0;
    while (y < h) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(h - y));
        vint64m1_t v = __riscv_vle64_v_i64m1(out_buf + y, vl);
        __riscv_vsse64_v_i64m1((int64_t *)(mp + (int64_t)y * width + x), byte_stride, v, vl);
        y += (int)vl;
    }
}
