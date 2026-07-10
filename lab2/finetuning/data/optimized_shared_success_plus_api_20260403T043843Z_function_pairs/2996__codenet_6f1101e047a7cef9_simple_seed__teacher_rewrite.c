/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2996
 * Dataset record id: teacher::codenet_6f1101e047a7cef9_simple_seed::grounded_direct_v1
 * sample_id: codenet_6f1101e047a7cef9_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
 * profile_bucket: vec1d_int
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
int count_paths_simple(int a, int b, const int *blocked_xy, int n, int *dp) {
    int cols = b + 1;
    int total = (a + 1) * cols;
    for (int idx = total - 1; idx >= 0; --idx) {
        int x = idx / cols;
        int y = idx % cols;
        int blocked = 0;
        for (int i = 0; i < n; ++i) {
            if (x == blocked_xy[2 * i] && y == blocked_xy[2 * i + 1]) {
                blocked = 1;
                break;
            }
        }
        if (blocked) {
            dp[idx] = 0;
        } else if (x == a && y == b) {
            dp[idx] = 1;
        } else {
            int down = (x < a) ? dp[idx + cols] : 0;
            int right = (y < b) ? dp[idx + 1] : 0;
            dp[idx] = down + right;
        }
    }
    return dp[0];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_paths_simple(int a, int b, const int *blocked_xy, int n, int *dp)
{
    int cols = b + 1;

    int32_t *dp32 = (int32_t *)dp;
    const int32_t *blk32 = (const int32_t *)blocked_xy;

    for (int x = a; x >= 0; --x) {
        unsigned char blocked_row[(size_t)cols];
        __builtin_memset(blocked_row, 0, (size_t)cols);

        for (int i = 0; i < n; ++i) {
            int bx = (int)blk32[2 * i];
            int by = (int)blk32[2 * i + 1];
            if (bx == x && (unsigned)by < (unsigned)cols) blocked_row[by] = 1;
        }

        int32_t *row = dp32 + (ptrdiff_t)x * (ptrdiff_t)cols;
        int32_t *next = row + cols;

        int carry;
        if (blocked_row[b]) {
            row[b] = 0;
            carry = 0;
        } else if (x == a) {
            row[b] = 1;
            carry = 1;
        } else {
            row[b] = next[b];
            carry = (int)row[b];
        }

        int y = b - 1;
        while (y >= 0) {
            if (blocked_row[y]) {
                row[y] = 0;
                carry = 0;
                --y;
                continue;
            }

            int seg_end = y;
            while (y >= 0 && !blocked_row[y]) --y;
            int seg_start = y + 1;
            int len = seg_end - seg_start + 1;

            if (x < a) {
                int yy = seg_start;
                while (yy <= seg_end) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(seg_end - yy + 1));
                    vint32m1_t vdown = __riscv_vle32_v_i32m1((const int32_t *)(next + yy), vl);
                    __riscv_vse32_v_i32m1((int32_t *)(row + yy), vdown, vl);
                    yy += (int)vl;
                }
            } else {
                int yy = seg_start;
                while (yy <= seg_end) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(seg_end - yy + 1));
                    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                    __riscv_vse32_v_i32m1((int32_t *)(row + yy), vzero, vl);
                    yy += (int)vl;
                }
            }

            for (int step = 1; step < len; step <<= 1) {
                int yy = seg_start;
                int last = seg_end - step;
                while (yy <= last) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(last - yy + 1));
                    vint32m1_t va = __riscv_vle32_v_i32m1((const int32_t *)(row + yy), vl);
                    vint32m1_t vb = __riscv_vle32_v_i32m1((const int32_t *)(row + yy + step), vl);
                    vint32m1_t vs = __riscv_vadd_vv_i32m1(va, vb, vl);
                    __riscv_vse32_v_i32m1((int32_t *)(row + yy), vs, vl);
                    yy += (int)vl;
                }
            }

            int yy = seg_start;
            while (yy <= seg_end) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(seg_end - yy + 1));
                vint32m1_t vs = __riscv_vle32_v_i32m1((const int32_t *)(row + yy), vl);
                vs = __riscv_vadd_vx_i32m1(vs, (int32_t)carry, vl);
                __riscv_vse32_v_i32m1((int32_t *)(row + yy), vs, vl);
                yy += (int)vl;
            }

            carry = (int)row[seg_start];
        }
    }

    return dp[0];
}
