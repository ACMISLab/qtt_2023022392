/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1846
 * Dataset record id: teacher::codenet_4229ebe9137fba6a_variant_b::grounded_direct_v1
 * sample_id: codenet_4229ebe9137fba6a_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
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
int locate_matrix_predecessor_patch(int rows, int cols, const int matrix[rows][cols], int target, int *predecessor) {
    int r = 0;
    int c = cols - 1;
    int found = 0;
    int best_value = -1;
    int best_neighbor_sum = 0;

    while (r < rows && c >= 0) {
        int current = matrix[r][c];
        if (current < target) {
            int sum = 0;
            int rr = r - 1;
            while (rr <= r + 1) {
                int cc = c - 1;
                while (cc <= c + 1) {
                    if (rr >= 0 && rr < rows && cc >= 0 && cc < cols) {
                        sum += matrix[rr][cc];
                    }
                    cc++;
                }
                rr++;
            }

            if (!found || current > best_value || (current == best_value && sum > best_neighbor_sum)) {
                found = 1;
                best_value = current;
                best_neighbor_sum = sum;
            }
            r++;
        } else {
            c--;
        }
    }

    if (!found) {
        if (predecessor) {
            *predecessor = -1;
        }
        return 0;
    }

    if (predecessor) {
        *predecessor = best_value;
    }
    return best_neighbor_sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int locate_matrix_predecessor_patch(int rows, int cols, const int matrix[rows][cols], int target, int *predecessor)
{
    int r = 0;
    int c = cols - 1;
    int found = 0;
    int best_value = -1;
    int best_neighbor_sum = 0;

    while (r < rows && c >= 0) {
        int current = matrix[r][c];
        if (current < target) {
            int rr_start = (r > 0) ? (r - 1) : r;
            int rr_end = (r + 1 < rows) ? (r + 1) : (rows - 1);
            int cc_start = (c > 0) ? (c - 1) : c;
            int cc_end = (c + 1 < cols) ? (c + 1) : (cols - 1);
            int seg_len = cc_end - cc_start + 1;

            size_t vl = __riscv_vsetvl_e32m1((size_t)seg_len);
            vint32m1_t acc = __riscv_vmv_v_x_i32m1(0, vl);
            for (int rr = rr_start; rr <= rr_end; ++rr) {
                vint32m1_t v = __riscv_vle32_v_i32m1(&matrix[rr][cc_start], vl);
                acc = __riscv_vadd_vv_i32m1(acc, v, vl);
            }

            vint32m1_t z = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(acc, z, vl);

            int sum = 0;
            __riscv_vse32_v_i32m1(&sum, red, 1);

            if (!found || current > best_value || (current == best_value && sum > best_neighbor_sum)) {
                found = 1;
                best_value = current;
                best_neighbor_sum = sum;
            }
            r++;
        } else {
            c--;
        }
    }

    if (!found) {
        if (predecessor) {
            *predecessor = -1;
        }
        return 0;
    }

    if (predecessor) {
        *predecessor = best_value;
    }
    return best_neighbor_sum;
}
