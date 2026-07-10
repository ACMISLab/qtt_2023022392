/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6515
 * Dataset record id: teacher::codenet_1bc600353cf49f94_variant_b::invalid_symbol_blacklist_retry_v1
 * sample_id: codenet_1bc600353cf49f94_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
int rebalance_matrix_rows(float *matrix, int rows, int cols, int stride, float bias, float *row_score) {
    if (!matrix || !row_score || rows <= 0 || cols <= 0 || stride < cols) {
        return -1;
    }

    int r = 0;
    int swaps = 0;
    while (r < rows) {
        float *row = matrix + r * stride;

        if (cols == 1) {
            row_score[r] = row[0];
            r++;
            continue;
        }

        int i = 0;
        int j = cols - 1;
        int mid = cols >> 1;
        float pivot = (row[0] + row[mid] + row[cols - 1]) / 3.0f + bias;

        while (1) {
            while (i <= j && row[i] < pivot) {
                i++;
            }
            while (i <= j && row[j] > pivot) {
                j--;
            }
            if (i >= j) {
                break;
            }

            float tmp = row[i];
            row[i] = row[j];
            row[j] = tmp;
            swaps++;

            i++;
            j--;
        }

        float low_sum = 0.0f;
        float high_sum = 0.0f;
        int c = 0;
        while (c < i && c < cols) {
            low_sum += row[c];
            c++;
        }
        while (c < cols) {
            high_sum += row[c];
            c++;
        }

        row_score[r] = low_sum - high_sum;
        r++;
    }

    return swaps;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int rebalance_matrix_rows(float *matrix, int rows, int cols, int stride, float bias, float *row_score)
{
    if (!matrix || !row_score || rows <= 0 || cols <= 0 || stride < cols) {
        return -1;
    }

    int swaps = 0;
    int r = 0;

    while (r < rows) {
        float *row = matrix + r * stride;

        if (cols == 1) {
            row_score[r] = row[0];
            r++;
            continue;
        }

        int i = 0;
        int j = cols - 1;
        int mid = cols >> 1;
        float pivot = (row[0] + row[mid] + row[cols - 1]) / 3.0f + bias;

        while (1) {
            while (i <= j && row[i] < pivot) {
                i++;
            }
            while (i <= j && row[j] > pivot) {
                j--;
            }
            if (i >= j) {
                break;
            }

            float tmp = row[i];
            row[i] = row[j];
            row[j] = tmp;
            swaps++;

            i++;
            j--;
        }

        float low_sum = 0.0f;
        float high_sum = 0.0f;
        int split = i;
        if (split > cols) {
            split = cols;
        }

        if (split > 0) {
            int c = 0;
            size_t vlmax = __riscv_vsetvl_e32m1((size_t)split);
            vfloat32m1_t vacc = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);

            while (c < split) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(split - c));
                vfloat32m1_t v = __riscv_vle32_v_f32m1(row + c, vl);
                vacc = __riscv_vfadd_vv_f32m1(vacc, v, vl);
                c += (int)vl;
            }

            size_t vl = __riscv_vsetvl_e32m1((size_t)split);
            vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vl);
            vfloat32m1_t vsum = __riscv_vfredosum_vs_f32m1_f32m1(vacc, vzero, vl);
            low_sum = __riscv_vfmv_f_s_f32m1_f32(vsum);
        }

        if (split < cols) {
            int c = split;
            int len = cols - split;
            size_t vlmax = __riscv_vsetvl_e32m1((size_t)len);
            vfloat32m1_t vacc = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);

            while (c < cols) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
                vfloat32m1_t v = __riscv_vle32_v_f32m1(row + c, vl);
                vacc = __riscv_vfadd_vv_f32m1(vacc, v, vl);
                c += (int)vl;
            }

            size_t vl = __riscv_vsetvl_e32m1((size_t)len);
            vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vl);
            vfloat32m1_t vsum = __riscv_vfredosum_vs_f32m1_f32m1(vacc, vzero, vl);
            high_sum = __riscv_vfmv_f_s_f32m1_f32(vsum);
        }

        row_score[r] = low_sum - high_sum;
        r++;
    }

    return swaps;
}
