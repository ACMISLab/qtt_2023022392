/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4547
 * Dataset record id: teacher::codenet_afdee040a74fbbb3_variant_b::grounded_direct_v1
 * sample_id: codenet_afdee040a74fbbb3_variant_b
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
void periodic_neighbor_accumulate(const int *src, int rows, int cols, int *dst)
{
    if (rows <= 0 || cols <= 0) {
        return;
    }

    int total = rows * cols;
    for (int idx = 0; idx < total; ++idx) {
        dst[idx] = src[idx];
    }

    int limit = rows < cols ? rows : cols;
    for (int step = 2; step * step <= limit; ++step) {
        for (int r = step; r < rows; r += step) {
            for (int c = step; c < cols; c += step) {
                int sum = 0;
                int count = 0;

                for (int dr = -1; dr <= 1; ++dr) {
                    int rr = r + dr;
                    if (rr < 0 || rr >= rows) {
                        continue;
                    }

                    const int *row_ptr = src + rr * cols;
                    for (int dc = -1; dc <= 1; ++dc) {
                        int cc = c + dc;
                        if (cc < 0 || cc >= cols) {
                            continue;
                        }
                        sum += row_ptr[cc];
                        ++count;
                    }
                }

                int idx = r * cols + c;
                dst[idx] = (dst[idx] + sum) / (count + 1);
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void periodic_neighbor_accumulate(const int *src, int rows, int cols, int *dst)
{
    if (rows <= 0 || cols <= 0) {
        return;
    }

    int total = rows * cols;
    for (int idx = 0; idx < total; ) {
        size_t vl = __riscv_vsetvl_e32m4((size_t)(total - idx));
        vint32m4_t v = __riscv_vle32_v_i32m4(src + idx, vl);
        __riscv_vse32_v_i32m4(dst + idx, v, vl);
        idx += (int)vl;
    }

    int limit = rows < cols ? rows : cols;
    for (int step = 2; step * step <= limit; ++step) {
        for (int r = step; r < rows; r += step) {
            for (int c = step; c < cols; c += step) {
                int sum = 0;
                int count = 0;

                for (int dr = -1; dr <= 1; ++dr) {
                    int rr = r + dr;
                    if (rr < 0 || rr >= rows) {
                        continue;
                    }

                    const int *row_ptr = src + rr * cols;
                    for (int dc = -1; dc <= 1; ++dc) {
                        int cc = c + dc;
                        if (cc < 0 || cc >= cols) {
                            continue;
                        }
                        sum += row_ptr[cc];
                        ++count;
                    }
                }

                int out_idx = r * cols + c;
                dst[out_idx] = (dst[out_idx] + sum) / (count + 1);
            }
        }
    }
}
