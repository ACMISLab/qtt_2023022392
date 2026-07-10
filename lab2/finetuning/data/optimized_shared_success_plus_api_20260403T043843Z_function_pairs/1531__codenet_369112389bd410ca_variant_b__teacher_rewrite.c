/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1531
 * Dataset record id: teacher::codenet_369112389bd410ca_variant_b::grounded_direct_v1
 * sample_id: codenet_369112389bd410ca_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
int build_density_map(const int *input, int rows, int cols, int radius, int *output)
{
    if (input == 0 || output == 0 || rows <= 0 || cols <= 0 || radius < 0) {
        return 0;
    }

    int active_cells = 0;
    for (int r = 0; r < rows; ++r) {
        int r_begin = r - radius;
        int r_end = r + radius;
        if (r_begin < 0) {
            r_begin = 0;
        }
        if (r_end >= rows) {
            r_end = rows - 1;
        }

        for (int c = 0; c < cols; ++c) {
            int c_begin = c - radius;
            int c_end = c + radius;
            if (c_begin < 0) {
                c_begin = 0;
            }
            if (c_end >= cols) {
                c_end = cols - 1;
            }

            int sum = 0;
            for (int rr = r_begin; rr <= r_end; ++rr) {
                const int *row_ptr = input + rr * cols;
                for (int cc = c_begin; cc <= c_end; ++cc) {
                    sum += row_ptr[cc];
                }
            }

            output[r * cols + c] = sum;
            if (sum > 0) {
                active_cells++;
            }
        }
    }

    return active_cells;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_density_map(const int *input, int rows, int cols, int radius, int *output)
{
    if (input == 0 || output == 0 || rows <= 0 || cols <= 0 || radius < 0) {
        return 0;
    }

    int active_cells = 0;

    for (int r = 0; r < rows; ++r) {
        int r_begin = r - radius;
        int r_end = r + radius;
        if (r_begin < 0) r_begin = 0;
        if (r_end >= rows) r_end = rows - 1;

        for (int c = 0; c < cols; ++c) {
            int c_begin = c - radius;
            int c_end = c + radius;
            if (c_begin < 0) c_begin = 0;
            if (c_end >= cols) c_end = cols - 1;

            int width = c_end - c_begin + 1;
            size_t vlmax = __riscv_vsetvl_e32m1((size_t)width);
            vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

            for (int rr = r_begin; rr <= r_end; ++rr) {
                const int *row_ptr = input + rr * cols + c_begin;
                int off = 0;
                while (off < width) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(width - off));
                    vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(row_ptr + off), vl);
                    vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
                    off += (int)vl;
                }
            }

            vint32m1_t vinit = __riscv_vmv_v_x_i32m1(0, vlmax);
            vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vinit, vlmax);
            int sum = (int)__riscv_vmv_x_s_i32m1_i32(vred);

            output[r * cols + c] = sum;
            if (sum > 0) {
                active_cells++;
            }
        }
    }

    return active_cells;
}
