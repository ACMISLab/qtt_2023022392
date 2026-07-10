/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6839
 * Dataset record id: teacher::codenet_631d041df47f34d5_variant_b::grounded_direct_v1
 * sample_id: codenet_631d041df47f34d5_variant_b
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
void accumulate_stepwise_neighbors(const int *src, int rows, int cols, int *dst)
{
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0) {
        return;
    }

    int total = rows * cols;
    for (int t = 0; t < total; ++t) {
        dst[t] = 0;
    }

    int step_limit = rows < cols ? rows : cols;
    for (int step = 2; step < step_limit; ++step) {
        int idx = step * step;
        while (idx < total) {
            int r = idx / cols;
            int c = idx - r * cols;
            int acc = 0;
            int count = 0;

            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) {
                    continue;
                }
                int row_base = rr * cols;
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c + dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    acc += src[row_base + cc];
                    ++count;
                }
            }

            dst[r * cols + c] += acc / count;
            idx += step;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void accumulate_stepwise_neighbors(const int *src, int rows, int cols, int *dst)
{
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0) {
        return;
    }

    int total = rows * cols;
    for (int t = 0; t < total; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(total - t));
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(dst + t, vzero, vl);
        t += (int)vl;
    }

    int step_limit = rows < cols ? rows : cols;
    for (int step = 2; step < step_limit; ++step) {
        int idx = step * step;
        while (idx < total) {
            int r = idx / cols;
            int c = idx - r * cols;
            int acc = 0;
            int count = 0;

            if (r > 0 && r < rows - 1 && c > 0 && c < cols - 1) {
                size_t vl = __riscv_vsetvl_e32m1(3);
                vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vl);
                for (int rr = r - 1; rr <= r + 1; ++rr) {
                    const int *row_ptr = src + rr * cols + (c - 1);
                    vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)row_ptr, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, v, vl);
                }
                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vl);
                acc = __riscv_vmv_x_s_i32m1_i32(vred);
                count = 9;
            } else {
                for (int dr = -1; dr <= 1; ++dr) {
                    int rr = r + dr;
                    if (rr < 0 || rr >= rows) {
                        continue;
                    }
                    int row_base = rr * cols;
                    for (int dc = -1; dc <= 1; ++dc) {
                        int cc = c + dc;
                        if (cc < 0 || cc >= cols) {
                            continue;
                        }
                        acc += src[row_base + cc];
                        ++count;
                    }
                }
            }

            dst[r * cols + c] += acc / count;
            idx += step;
        }
    }
}
