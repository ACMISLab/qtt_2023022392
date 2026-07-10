/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3969
 * Dataset record id: teacher::codenet_98300f6a0dc166e2_variant_b::grounded_direct_v1
 * sample_id: codenet_98300f6a0dc166e2_variant_b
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
long long find_keys_and_sum_neighborhood(const int *matrix, int rows, int cols, const int *keys, int radius, int *found_cols)
{
    long long total = 0;
    if (!matrix || !keys || !found_cols || rows <= 0 || cols <= 0) {
        return 0;
    }

    if (radius < 0) {
        radius = 0;
    }

    for (int r = 0; r < rows; ++r) {
        int key = keys[r];
        int left = 0;
        int right = cols;

        while (left < right) {
            int mid = left + (right - left) / 2;
            int value = matrix[r * cols + mid];
            if (value < key) {
                left = mid + 1;
            } else {
                right = mid;
            }
        }

        int pos = -1;
        if (left < cols && matrix[r * cols + left] == key) {
            pos = left;
        }
        found_cols[r] = pos;

        if (pos >= 0) {
            int r0 = (r > 0) ? (r - 1) : r;
            int r1 = (r + 1 < rows) ? (r + 1) : r;
            int c0 = pos - radius;
            int c1 = pos + radius;

            if (c0 < 0) {
                c0 = 0;
            }
            if (c1 >= cols) {
                c1 = cols - 1;
            }

            for (int rr = r0; rr <= r1; ++rr) {
                int base = rr * cols;
                for (int cc = c0; cc <= c1; ++cc) {
                    total += matrix[base + cc];
                }
            }
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long find_keys_and_sum_neighborhood(const int *matrix, int rows, int cols, const int *keys, int radius, int *found_cols)
{
    long long total = 0;
    if (!matrix || !keys || !found_cols || rows <= 0 || cols <= 0) {
        return 0;
    }

    if (radius < 0) {
        radius = 0;
    }

    for (int r = 0; r < rows; ++r) {
        int key = keys[r];
        int left = 0;
        int right = cols;

        while (left < right) {
            int mid = left + (right - left) / 2;
            int value = matrix[r * cols + mid];
            if (value < key) {
                left = mid + 1;
            } else {
                right = mid;
            }
        }

        int pos = -1;
        if (left < cols && matrix[r * cols + left] == key) {
            pos = left;
        }
        found_cols[r] = pos;

        if (pos >= 0) {
            int r0 = (r > 0) ? (r - 1) : r;
            int r1 = (r + 1 < rows) ? (r + 1) : r;
            int c0 = pos - radius;
            int c1 = pos + radius;

            if (c0 < 0) {
                c0 = 0;
            }
            if (c1 >= cols) {
                c1 = cols - 1;
            }

            int span = c1 - c0 + 1;
            size_t vl = __riscv_vsetvl_e32mf2((size_t)span);
            vint64m1_t vacc = __riscv_vmv_v_x_i64m1(0, vl);
            long long tail_sum = 0;

            for (int rr = r0; rr <= r1; ++rr) {
                int base = rr * cols;
                const int *row = matrix + base + c0;
                int off = 0;

                for (; off + (int)vl <= span; off += (int)vl) {
                    vint32mf2_t v = __riscv_vle32_v_i32mf2(row + off, vl);
                    vint64m1_t v64 = __riscv_vwadd_vx_i64m1(v, 0, vl);
                    vacc = __riscv_vadd_vv_i64m1(vacc, v64, vl);
                }
                for (; off < span; ++off) {
                    tail_sum += (long long)row[off];
                }
            }

            vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vl);
            vint64m1_t vred = __riscv_vredsum_vs_i64m1_i64m1(vacc, vzero, vl);
            int64_t red_out[1];
            __riscv_vse64_v_i64m1(red_out, vred, 1);
            total += (long long)red_out[0] + tail_sum;
        }
    }

    return total;
}
