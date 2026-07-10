/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0386
 * Dataset record id: teacher::codenet_06eccf27330d1237_variant_b::grounded_direct_v1
 * sample_id: codenet_06eccf27330d1237_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
 * profile_bucket: mat2d_fp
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
int partition_rows_with_neighbor_sums(float *matrix, int rows, int cols, int pivot_col, float *neighbor_sums) {
    int total_swaps = 0;
    int r = 0;

    if (matrix == 0 || rows <= 0 || cols <= 0) {
        return 0;
    }

    if (pivot_col < 0) {
        pivot_col = 0;
    } else if (pivot_col >= cols) {
        pivot_col = cols - 1;
    }

    while (r < rows) {
        int base = r * cols;
        int local_pivot_col = (pivot_col + (r & 1)) % cols;
        float pivot = matrix[base + local_pivot_col];
        int i = 0;
        int j = cols - 1;

        while (i < j) {
            while (i < cols - 1 && matrix[base + i] >= pivot) {
                i++;
            }
            while (j > 0 && matrix[base + j] < pivot) {
                j--;
            }
            if (i < j) {
                float tmp = matrix[base + i];
                matrix[base + i] = matrix[base + j];
                matrix[base + j] = tmp;
                total_swaps++;
                i++;
                j--;
            }
        }

        if (neighbor_sums != 0) {
            float acc = 0.0f;
            int c = 1;
            while (c < cols - 1) {
                acc += matrix[base + c - 1] + matrix[base + c] + matrix[base + c + 1];
                c++;
            }
            neighbor_sums[r] = acc;
        }

        r++;
    }

    return total_swaps;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int partition_rows_with_neighbor_sums(float *matrix, int rows, int cols, int pivot_col, float *neighbor_sums)
{
    int total_swaps = 0;
    int r = 0;

    if (matrix == 0 || rows <= 0 || cols <= 0) {
        return 0;
    }

    if (pivot_col < 0) {
        pivot_col = 0;
    } else if (pivot_col >= cols) {
        pivot_col = cols - 1;
    }

    while (r < rows) {
        int base = r * cols;
        int local_pivot_col = (pivot_col + (r & 1)) % cols;
        float pivot = matrix[base + local_pivot_col];
        int i = 0;
        int j = cols - 1;

        while (i < j) {
            while (i < cols - 1 && matrix[base + i] >= pivot) {
                i++;
            }
            while (j > 0 && matrix[base + j] < pivot) {
                j--;
            }
            if (i < j) {
                float tmp = matrix[base + i];
                matrix[base + i] = matrix[base + j];
                matrix[base + j] = tmp;
                total_swaps++;
                i++;
                j--;
            }
        }

        if (neighbor_sums != 0) {
            size_t vl1 = __riscv_vsetvl_e32m1(1);
            vfloat32m1_t vacc = __riscv_vfmv_v_f_f32m1(0.0f, vl1);

            int c = 1;
            while (c < cols - 1) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));
                const float *left_ptr = matrix + base + (c - 1);

                vfloat32m1_t v_left = __riscv_vle32_v_f32m1(left_ptr, vl);
                vfloat32m1_t v_mid = __riscv_vle32_v_f32m1(left_ptr + 1, vl);
                vfloat32m1_t v_right = __riscv_vle32_v_f32m1(left_ptr + 2, vl);

                vfloat32m1_t v_sum = __riscv_vfadd_vv_f32m1(v_left, v_mid, vl);
                v_sum = __riscv_vfadd_vv_f32m1(v_sum, v_right, vl);

                vacc = __riscv_vfredosum_vs_f32m1_f32m1(v_sum, vacc, vl);

                c += (int)vl;
            }

            float out_buf[1];
            __riscv_vse32_v_f32m1(out_buf, vacc, 1);
            neighbor_sums[r] = out_buf[0];
        }

        r++;
    }

    return total_swaps;
}
