/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1257
 * Dataset record id: teacher::codenet_2ca23d1ffaea2501_variant_b::grounded_direct_v1
 * sample_id: codenet_2ca23d1ffaea2501_variant_b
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
void diffuse_matrix_rings(const int *input, int *output, int rows, int cols, int stride) {
    if (input == 0 || output == 0 || rows <= 0 || cols <= 0 || stride < cols) {
        return;
    }

    int r = 0;
    while (r < rows) {
        int c = 0;
        while (c < cols) {
            output[r * stride + c] = input[r * stride + c];
            c++;
        }
        r++;
    }

    r = 1;
    while (r < rows - 1) {
        int c = 1;
        while (c < cols - 1) {
            int center = input[r * stride + c];
            if (center > 0) {
                int k = 1;
                while (r - k >= 0 && r + k < rows && c - k >= 0 && c + k < cols) {
                    int share = center / (k + 1);
                    if (share == 0) {
                        break;
                    }

                    output[(r - k) * stride + c] += share;
                    output[(r + k) * stride + c] += share;
                    output[r * stride + (c - k)] += share;
                    output[r * stride + (c + k)] += share;

                    output[(r - k) * stride + (c - k)] += share / 2;
                    output[(r - k) * stride + (c + k)] += share / 2;
                    output[(r + k) * stride + (c - k)] += share / 2;
                    output[(r + k) * stride + (c + k)] += share / 2;

                    k++;
                }
            }
            c++;
        }
        r++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void diffuse_matrix_rings(const int *input, int *output, int rows, int cols, int stride)
{
    if (input == 0 || output == 0 || rows <= 0 || cols <= 0 || stride < cols) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        const int *src_row = input + r * stride;
        int *dst_row = output + r * stride;
        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t v = __riscv_vle32_v_i32m1(src_row + c, vl);
            __riscv_vse32_v_i32m1(dst_row + c, v, vl);
            c += (int)vl;
        }
    }

    for (int r = 1; r < rows - 1; ++r) {
        const int *in_row = input + r * stride;
        int *out_row = output + r * stride;
        const int up_room = r;
        const int down_room = rows - 1 - r;
        const int k_row_max = (up_room < down_room) ? up_room : down_room;

        for (int c = 1; c < cols - 1; ++c) {
            int center = in_row[c];
            if (center <= 0) {
                continue;
            }

            const int left_room = c;
            const int right_room = cols - 1 - c;
            const int k_col_max = (left_room < right_room) ? left_room : right_room;
            int kmax = (k_row_max < k_col_max) ? k_row_max : k_col_max;
            if (kmax <= 0) {
                continue;
            }

            int *out_up = out_row - stride;
            int *out_down = out_row + stride;
            for (int k = 1; k <= kmax; ++k) {
                int share = center / (k + 1);
                if (share == 0) {
                    break;
                }
                int half = share >> 1;
                int ck = c - k;
                int cp = c + k;

                out_up[c] += share;
                out_down[c] += share;
                out_row[ck] += share;
                out_row[cp] += share;

                out_up[ck] += half;
                out_up[cp] += half;
                out_down[ck] += half;
                out_down[cp] += half;

                out_up -= stride;
                out_down += stride;
            }
        }
    }
}
