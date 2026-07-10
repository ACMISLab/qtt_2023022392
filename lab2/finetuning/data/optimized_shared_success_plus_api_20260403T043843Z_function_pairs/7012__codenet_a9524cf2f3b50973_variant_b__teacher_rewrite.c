/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7012
 * Dataset record id: teacher::codenet_a9524cf2f3b50973_variant_b::grounded_direct_v1
 * sample_id: codenet_a9524cf2f3b50973_variant_b
 * split: val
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
int locate_neighborhood_peak(const int *matrix, int rows, int cols, int threshold)
{
    if (matrix == 0 || rows < 3 || cols < 3) {
        return -1;
    }

    int band = rows / 5;
    if (band < 1) {
        band = 1;
    }

    int prev = 1;
    int step = prev + band;
    if (step > rows - 2) {
        step = rows - 2;
    }

    while (1) {
        int c = 1;
        int best_in_row = 0;
        int has_best = 0;

        while (c < cols - 1) {
            int base = step * cols + c;
            int sum3x3 =
                matrix[base - cols - 1] + matrix[base - cols] + matrix[base - cols + 1] +
                matrix[base - 1] + matrix[base] + matrix[base + 1] +
                matrix[base + cols - 1] + matrix[base + cols] + matrix[base + cols + 1];

            if (!has_best || sum3x3 > best_in_row) {
                best_in_row = sum3x3;
                has_best = 1;
            }
            c++;
        }

        if (has_best && best_in_row >= threshold) {
            break;
        }
        if (step == rows - 2) {
            break;
        }

        prev = step;
        step += band;
        if (step > rows - 2) {
            step = rows - 2;
        }
        if (prev == step) {
            break;
        }
    }

    int r = prev;
    if (r < 1) {
        r = 1;
    }

    while (r <= step && r < rows - 1) {
        int c = 1;
        while (c < cols - 1) {
            int base = r * cols + c;
            int sum3x3 =
                matrix[base - cols - 1] + matrix[base - cols] + matrix[base - cols + 1] +
                matrix[base - 1] + matrix[base] + matrix[base + 1] +
                matrix[base + cols - 1] + matrix[base + cols] + matrix[base + cols + 1];

            if (sum3x3 >= threshold) {
                return base;
            }
            c++;
        }
        r++;
    }

    return -1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int locate_neighborhood_peak(const int *matrix, int rows, int cols, int threshold)
{
    if (matrix == 0 || rows < 3 || cols < 3) {
        return -1;
    }

    int band = rows / 5;
    if (band < 1) {
        band = 1;
    }

    int prev = 1;
    int step = prev + band;
    if (step > rows - 2) {
        step = rows - 2;
    }

    while (1) {
        const int min_i32 = (-2147483647 - 1);
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)(cols - 2));
        vint32m1_t vmax = __riscv_vmv_v_x_i32m1(min_i32, vlmax);
        int c = 1;

        while (c < cols - 1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));

            const int32_t *row_m1 = (const int32_t *)(matrix + (step - 1) * cols + c);
            const int32_t *row_0 = (const int32_t *)(matrix + step * cols + c);
            const int32_t *row_p1 = (const int32_t *)(matrix + (step + 1) * cols + c);

            vint32m1_t a0 = __riscv_vle32_v_i32m1(row_m1 - 1, vl);
            vint32m1_t a1 = __riscv_vle32_v_i32m1(row_m1, vl);
            vint32m1_t a2 = __riscv_vle32_v_i32m1(row_m1 + 1, vl);

            vint32m1_t b0 = __riscv_vle32_v_i32m1(row_0 - 1, vl);
            vint32m1_t b1 = __riscv_vle32_v_i32m1(row_0, vl);
            vint32m1_t b2 = __riscv_vle32_v_i32m1(row_0 + 1, vl);

            vint32m1_t c0 = __riscv_vle32_v_i32m1(row_p1 - 1, vl);
            vint32m1_t c1 = __riscv_vle32_v_i32m1(row_p1, vl);
            vint32m1_t c2 = __riscv_vle32_v_i32m1(row_p1 + 1, vl);

            vint32m1_t sum = __riscv_vadd_vv_i32m1(a0, a1, vl);
            sum = __riscv_vadd_vv_i32m1(sum, a2, vl);
            sum = __riscv_vadd_vv_i32m1(sum, b0, vl);
            sum = __riscv_vadd_vv_i32m1(sum, b1, vl);
            sum = __riscv_vadd_vv_i32m1(sum, b2, vl);
            sum = __riscv_vadd_vv_i32m1(sum, c0, vl);
            sum = __riscv_vadd_vv_i32m1(sum, c1, vl);
            sum = __riscv_vadd_vv_i32m1(sum, c2, vl);

            vmax = __riscv_vmax_vv_i32m1(vmax, sum, vl);

            c += (int)vl;
        }

        vint32m1_t init = __riscv_vmv_v_x_i32m1(min_i32, vlmax);
        vint32m1_t red = __riscv_vredmax_vs_i32m1_i32m1(vmax, init, vlmax);
        int best_in_row = __riscv_vmv_x_s_i32m1_i32(red);

        if (best_in_row >= threshold) {
            break;
        }
        if (step == rows - 2) {
            break;
        }

        prev = step;
        step += band;
        if (step > rows - 2) {
            step = rows - 2;
        }
        if (prev == step) {
            break;
        }
    }

    int r = prev;
    if (r < 1) {
        r = 1;
    }

    while (r <= step && r < rows - 1) {
        int c = 1;

        while (c < cols - 1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));

            const int32_t *row_m1 = (const int32_t *)(matrix + (r - 1) * cols + c);
            const int32_t *row_0 = (const int32_t *)(matrix + r * cols + c);
            const int32_t *row_p1 = (const int32_t *)(matrix + (r + 1) * cols + c);

            vint32m1_t a0 = __riscv_vle32_v_i32m1(row_m1 - 1, vl);
            vint32m1_t a1 = __riscv_vle32_v_i32m1(row_m1, vl);
            vint32m1_t a2 = __riscv_vle32_v_i32m1(row_m1 + 1, vl);

            vint32m1_t b0 = __riscv_vle32_v_i32m1(row_0 - 1, vl);
            vint32m1_t b1 = __riscv_vle32_v_i32m1(row_0, vl);
            vint32m1_t b2 = __riscv_vle32_v_i32m1(row_0 + 1, vl);

            vint32m1_t c0 = __riscv_vle32_v_i32m1(row_p1 - 1, vl);
            vint32m1_t c1 = __riscv_vle32_v_i32m1(row_p1, vl);
            vint32m1_t c2 = __riscv_vle32_v_i32m1(row_p1 + 1, vl);

            vint32m1_t sum = __riscv_vadd_vv_i32m1(a0, a1, vl);
            sum = __riscv_vadd_vv_i32m1(sum, a2, vl);
            sum = __riscv_vadd_vv_i32m1(sum, b0, vl);
            sum = __riscv_vadd_vv_i32m1(sum, b1, vl);
            sum = __riscv_vadd_vv_i32m1(sum, b2, vl);
            sum = __riscv_vadd_vv_i32m1(sum, c0, vl);
            sum = __riscv_vadd_vv_i32m1(sum, c1, vl);
            sum = __riscv_vadd_vv_i32m1(sum, c2, vl);

            vbool32_t hit = __riscv_vmsge_vx_i32m1_b32(sum, threshold, vl);
            long first = __riscv_vfirst_m_b32(hit, vl);
            if (first >= 0) {
                return r * cols + c + (int)first;
            }

            c += (int)vl;
        }

        r++;
    }

    return -1;
}
