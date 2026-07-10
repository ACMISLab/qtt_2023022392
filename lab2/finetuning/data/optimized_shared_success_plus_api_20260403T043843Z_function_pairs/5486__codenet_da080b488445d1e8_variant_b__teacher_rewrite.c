/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5486
 * Dataset record id: teacher::codenet_da080b488445d1e8_variant_b::grounded_direct_v1
 * sample_id: codenet_da080b488445d1e8_variant_b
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
int count_limited_jump_paths(const int *blocked, int rows, int cols, int max_jump, int *paths) {
    const int mod = 1000000007;
    if (!blocked || !paths || rows <= 0 || cols <= 0) {
        return 0;
    }

    if (max_jump < 1) {
        max_jump = 1;
    }
    int jump_cap = max_jump < 10 ? max_jump : 10;

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int idx = r * cols + c;

            if (blocked[idx] != 0) {
                paths[idx] = 0;
                continue;
            }

            if (r == 0 && c == 0) {
                paths[idx] = 1;
                continue;
            }

            long long acc = 0;

            for (int step = 1; step <= jump_cap && step <= c; ++step) {
                acc += paths[idx - step];
                if (acc >= (long long)mod * 16) {
                    acc %= mod;
                }
            }

            for (int step = 1; step <= jump_cap && step <= r; ++step) {
                acc += paths[idx - step * cols];
                if (acc >= (long long)mod * 16) {
                    acc %= mod;
                }
            }

            paths[idx] = (int)(acc % mod);
        }
    }

    return paths[(rows - 1) * cols + (cols - 1)];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_limited_jump_paths(const int *blocked, int rows, int cols, int max_jump, int *paths)
{
    const int mod = 1000000007;
    if (!blocked || !paths || rows <= 0 || cols <= 0) {
        return 0;
    }

    if (max_jump < 1) {
        max_jump = 1;
    }
    int jump_cap = max_jump < 10 ? max_jump : 10;
    int *col_sum = (int *)__builtin_alloca((size_t)cols * sizeof(int));

    for (int c = 0; c < cols; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(col_sum + c, vzero, vl);
        c += (int)vl;
    }

    for (int r = 0; r < rows; ++r) {
        int row_sum = 0;
        int row_base = r * cols;

        for (int c = 0; c < cols; ++c) {
            int idx = row_base + c;
            int val;

            if (blocked[idx] != 0) {
                val = 0;
            } else if (r == 0 && c == 0) {
                val = 1;
            } else {
                int acc = row_sum + col_sum[c];
                if (acc >= mod) {
                    acc -= mod;
                }
                val = acc;
            }

            paths[idx] = val;

            row_sum += val;
            if (row_sum >= mod) {
                row_sum -= mod;
            }
            if (c >= jump_cap) {
                row_sum -= paths[idx - jump_cap];
                if (row_sum < 0) {
                    row_sum += mod;
                }
            }
        }

        const int *row_ptr = paths + row_base;
        const int *old_ptr = (r >= jump_cap) ? (paths + (r - jump_cap) * cols) : (const int *)0;

        for (int c = 0; c < cols; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t vcol = __riscv_vle32_v_i32m1(col_sum + c, vl);
            vint32m1_t vadd = __riscv_vle32_v_i32m1(row_ptr + c, vl);
            vcol = __riscv_vadd_vv_i32m1(vcol, vadd, vl);

            if (r >= jump_cap) {
                vint32m1_t vsub = __riscv_vle32_v_i32m1(old_ptr + c, vl);
                vcol = __riscv_vsub_vv_i32m1(vcol, vsub, vl);
            }

            vbool32_t mge = __riscv_vmsge_vx_i32m1_b32(vcol, mod, vl);
            vcol = __riscv_vsub_vx_i32m1_m(mge, vcol, mod, vl);

            vbool32_t mlt = __riscv_vmslt_vx_i32m1_b32(vcol, 0, vl);
            vcol = __riscv_vadd_vx_i32m1_m(mlt, vcol, mod, vl);

            __riscv_vse32_v_i32m1(col_sum + c, vcol, vl);
            c += (int)vl;
        }
    }

    return paths[(rows - 1) * cols + (cols - 1)];
}
