/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1300
 * Dataset record id: teacher::codenet_2e4693aa92d74169_variant_b::grounded_direct_v1
 * sample_id: codenet_2e4693aa92d74169_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
void fold_rows_with_marker_neighborhood(const int *input, int rows, int cols, int marker, int *output) {
    int r = 0;
    while (r < rows) {
        const int *in_row = input + r * cols;
        const int *prev_row = (r > 0) ? (input + (r - 1) * cols) : in_row;
        int *out_row = output + r * cols;

        int active = 0;
        while (active < cols && in_row[active] != marker) {
            active++;
        }

        int c = 0;
        while (c < active) {
            int sum = in_row[c];
            if (r > 0) {
                sum += prev_row[c];
            }
            if (c > 0) {
                sum += in_row[c - 1];
            }
            if (r > 0 && c > 0) {
                sum += prev_row[c - 1];
            }

            out_row[active - 1 - c] = sum;
            c++;
        }

        while (c < cols) {
            out_row[c] = 0;
            c++;
        }

        r++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void fold_rows_with_marker_neighborhood(const int *input, int rows, int cols, int marker, int *output)
{
    int r = 0;
    while (r < rows) {
        const int *in_row = input + r * cols;
        const int *prev_row = (r > 0) ? (input + (r - 1) * cols) : in_row;
        int *out_row = output + r * cols;

        int active = 0;
        while (active < cols && in_row[active] != marker) {
            active++;
        }

        if (active > 0) {
            out_row[active - 1] = (r > 0) ? (in_row[0] + prev_row[0]) : in_row[0];

            int c = 1;
            if (r > 0) {
                while (c < active) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(active - c));
                    vint32m1_t v_in = __riscv_vle32_v_i32m1(in_row + c, vl);
                    vint32m1_t v_prev = __riscv_vle32_v_i32m1(prev_row + c, vl);
                    vint32m1_t v_sum = __riscv_vadd_vv_i32m1(v_in, v_prev, vl);

                    vint32m1_t v_in_left = __riscv_vle32_v_i32m1(in_row + c - 1, vl);
                    vint32m1_t v_prev_left = __riscv_vle32_v_i32m1(prev_row + c - 1, vl);
                    vint32m1_t v_left_sum = __riscv_vadd_vv_i32m1(v_in_left, v_prev_left, vl);

                    v_sum = __riscv_vadd_vv_i32m1(v_sum, v_left_sum, vl);
                    int *out_base = out_row + (active - 1 - c);
                    __riscv_vsse32_v_i32m1(out_base, -(ptrdiff_t)sizeof(int), v_sum, vl);
                    c += (int)vl;
                }
            } else {
                while (c < active) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(active - c));
                    vint32m1_t v_in = __riscv_vle32_v_i32m1(in_row + c, vl);
                    vint32m1_t v_in_left = __riscv_vle32_v_i32m1(in_row + c - 1, vl);
                    vint32m1_t v_sum = __riscv_vadd_vv_i32m1(v_in, v_in_left, vl);
                    int *out_base = out_row + (active - 1 - c);
                    __riscv_vsse32_v_i32m1(out_base, -(ptrdiff_t)sizeof(int), v_sum, vl);
                    c += (int)vl;
                }
            }
        }

        int c = active;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t v_zero = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(out_row + c, v_zero, vl);
            c += (int)vl;
        }

        r++;
    }
}
