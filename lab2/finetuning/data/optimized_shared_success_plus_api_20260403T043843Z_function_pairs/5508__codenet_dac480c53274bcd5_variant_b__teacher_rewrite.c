/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5508
 * Dataset record id: teacher::codenet_dac480c53274bcd5_variant_b::grounded_direct_v1
 * sample_id: codenet_dac480c53274bcd5_variant_b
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
void matrix_gap_sort_neighbor_accumulate(const int *input, int rows, int cols, int gap, int *sorted, int *accum)
{
    int r, c, phase;
    if (input == 0 || sorted == 0 || accum == 0 || rows <= 0 || cols <= 0) {
        return;
    }

    if (gap <= 0) {
        gap = 1;
    }
    if (gap > cols) {
        gap = cols;
    }

    for (r = 0; r < rows; ++r) {
        const int *src_row = input + r * cols;
        int *dst_row = sorted + r * cols;
        for (c = 0; c < cols; ++c) {
            dst_row[c] = src_row[c];
        }
    }

    for (r = 0; r < rows; ++r) {
        int *row = sorted + r * cols;
        for (phase = 0; phase < gap; ++phase) {
            for (c = phase + gap; c < cols; c += gap) {
                int tmp = row[c];
                int j = c;
                while (j - gap >= phase && row[j - gap] > tmp) {
                    row[j] = row[j - gap];
                    j -= gap;
                }
                row[j] = tmp;
            }
        }
    }

    for (r = 0; r < rows; ++r) {
        for (c = 0; c < cols; ++c) {
            int sum = 0;
            int r0 = (r > 0) ? (r - 1) : r;
            int r1 = (r + 1 < rows) ? (r + 1) : r;
            int c0 = (c > 0) ? (c - 1) : c;
            int c1 = (c + 1 < cols) ? (c + 1) : c;
            int rr, cc;

            for (rr = r0; rr <= r1; ++rr) {
                const int *neighbor_row = sorted + rr * cols;
                for (cc = c0; cc <= c1; ++cc) {
                    sum += neighbor_row[cc];
                }
            }

            accum[r * cols + c] = sum;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void matrix_gap_sort_neighbor_accumulate(const int *input, int rows, int cols, int gap, int *sorted, int *accum)
{
    int r, c, phase;
    if (input == 0 || sorted == 0 || accum == 0 || rows <= 0 || cols <= 0) {
        return;
    }

    if (gap <= 0) {
        gap = 1;
    }
    if (gap > cols) {
        gap = cols;
    }

    for (r = 0; r < rows; ++r) {
        const int *src_row = input + r * cols;
        int *dst_row = sorted + r * cols;
        for (int offset = 0; offset < cols;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - offset));
            vint32m1_t v = __riscv_vle32_v_i32m1(src_row + offset, vl);
            __riscv_vse32_v_i32m1(dst_row + offset, v, vl);
            offset += (int)vl;
        }
    }

    for (r = 0; r < rows; ++r) {
        int *row = sorted + r * cols;
        for (phase = 0; phase < gap; ++phase) {
            for (c = phase + gap; c < cols; c += gap) {
                int tmp = row[c];
                int j = c;
                while (j - gap >= phase && row[j - gap] > tmp) {
                    row[j] = row[j - gap];
                    j -= gap;
                }
                row[j] = tmp;
            }
        }
    }

    for (r = 0; r < rows; ++r) {
        const int *row_center = sorted + r * cols;
        const int *row_up = row_center;
        const int *row_down = row_center;
        int has_up = 0;
        int has_down = 0;
        int *dst_row = accum + r * cols;

        if (r > 0) {
            row_up = sorted + (r - 1) * cols;
            has_up = 1;
        }
        if (r + 1 < rows) {
            row_down = sorted + (r + 1) * cols;
            has_down = 1;
        }

        if (cols == 1) {
            int sum = row_center[0];
            if (has_up) {
                sum += row_up[0];
            }
            if (has_down) {
                sum += row_down[0];
            }
            dst_row[0] = sum;
            continue;
        }

        {
            int sum_left = row_center[0] + row_center[1];
            if (has_up) {
                sum_left += row_up[0] + row_up[1];
            }
            if (has_down) {
                sum_left += row_down[0] + row_down[1];
            }
            dst_row[0] = sum_left;
        }

        {
            int base = 1;
            int interior = cols - 2;
            while (interior > 0) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)interior);

                vint32m1_t l = __riscv_vle32_v_i32m1(row_center + base - 1, vl);
                vint32m1_t m = __riscv_vle32_v_i32m1(row_center + base, vl);
                vint32m1_t rr = __riscv_vle32_v_i32m1(row_center + base + 1, vl);
                vint32m1_t sum = __riscv_vadd_vv_i32m1(l, m, vl);
                sum = __riscv_vadd_vv_i32m1(sum, rr, vl);

                if (has_up) {
                    vint32m1_t ul = __riscv_vle32_v_i32m1(row_up + base - 1, vl);
                    vint32m1_t um = __riscv_vle32_v_i32m1(row_up + base, vl);
                    vint32m1_t ur = __riscv_vle32_v_i32m1(row_up + base + 1, vl);
                    vint32m1_t us = __riscv_vadd_vv_i32m1(ul, um, vl);
                    us = __riscv_vadd_vv_i32m1(us, ur, vl);
                    sum = __riscv_vadd_vv_i32m1(sum, us, vl);
                }

                if (has_down) {
                    vint32m1_t dl = __riscv_vle32_v_i32m1(row_down + base - 1, vl);
                    vint32m1_t dm = __riscv_vle32_v_i32m1(row_down + base, vl);
                    vint32m1_t dr = __riscv_vle32_v_i32m1(row_down + base + 1, vl);
                    vint32m1_t ds = __riscv_vadd_vv_i32m1(dl, dm, vl);
                    ds = __riscv_vadd_vv_i32m1(ds, dr, vl);
                    sum = __riscv_vadd_vv_i32m1(sum, ds, vl);
                }

                __riscv_vse32_v_i32m1(dst_row + base, sum, vl);

                base += (int)vl;
                interior -= (int)vl;
            }
        }

        {
            int last = cols - 1;
            int sum_right = row_center[last - 1] + row_center[last];
            if (has_up) {
                sum_right += row_up[last - 1] + row_up[last];
            }
            if (has_down) {
                sum_right += row_down[last - 1] + row_down[last];
            }
            dst_row[last] = sum_right;
        }
    }
}
