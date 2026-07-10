/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5306
 * Dataset record id: teacher::codenet_d2ea84a41294a215_variant_b::grounded_direct_v1
 * sample_id: codenet_d2ea84a41294a215_variant_b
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
int partition_rows_by_energy(float *matrix, int rows, int cols, int pivot_row) {
    if (matrix == 0 || rows <= 0 || cols <= 0 || pivot_row < 0 || pivot_row >= rows) {
        return -1;
    }

    int c = 0;
    float pivot_energy = 0.0f;
    while (c < cols) {
        float v = matrix[pivot_row * cols + c];
        pivot_energy += v * v;
        c++;
    }

    if (pivot_row != 0) {
        c = 0;
        while (c < cols) {
            float t = matrix[c];
            matrix[c] = matrix[pivot_row * cols + c];
            matrix[pivot_row * cols + c] = t;
            c++;
        }
    }

    int i = 1;
    int j = rows - 1;

    while (i <= j) {
        while (i <= j) {
            float e_left = 0.0f;
            c = 0;
            while (c < cols) {
                float v = matrix[i * cols + c];
                e_left += v * v;
                c++;
            }
            if (e_left > pivot_energy) {
                break;
            }
            i++;
        }

        while (i <= j) {
            float e_right = 0.0f;
            c = 0;
            while (c < cols) {
                float v = matrix[j * cols + c];
                e_right += v * v;
                c++;
            }
            if (e_right <= pivot_energy) {
                break;
            }
            j--;
        }

        if (i < j) {
            c = 0;
            while (c < cols) {
                float t = matrix[i * cols + c];
                matrix[i * cols + c] = matrix[j * cols + c];
                matrix[j * cols + c] = t;
                c++;
            }
            i++;
            j--;
        }
    }

    c = 0;
    while (c < cols) {
        float t = matrix[c];
        matrix[c] = matrix[j * cols + c];
        matrix[j * cols + c] = t;
        c++;
    }

    return j;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int partition_rows_by_energy(float *matrix, int rows, int cols, int pivot_row)
{
    if (matrix == 0 || rows <= 0 || cols <= 0 || pivot_row < 0 || pivot_row >= rows) {
        return -1;
    }

    int pivot_base = pivot_row * cols;
    unsigned long vlmax = __riscv_vsetvl_e32m1((unsigned long)cols);
    vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);

    int c = 0;
    vfloat32m1_t vsum_pivot = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
    while (c < cols) {
        unsigned long vl = __riscv_vsetvl_e32m1((unsigned long)(cols - c));
        vfloat32m1_t v = __riscv_vle32_v_f32m1(matrix + pivot_base + c, vl);
        vfloat32m1_t vsq = __riscv_vfmul_vv_f32m1(v, v, vl);
        vsum_pivot = __riscv_vfadd_vv_f32m1(vsum_pivot, vsq, vl);
        c += (int)vl;
    }
    vfloat32m1_t vred_pivot = __riscv_vfredusum_vs_f32m1_f32m1(vsum_pivot, vzero, vlmax);
    float pivot_energy = __riscv_vfmv_f_s_f32m1_f32(vred_pivot);

    if (pivot_row != 0) {
        c = 0;
        while (c < cols) {
            unsigned long vl = __riscv_vsetvl_e32m1((unsigned long)(cols - c));
            float *top = matrix + c;
            float *pivot = matrix + pivot_base + c;
            vfloat32m1_t v_top = __riscv_vle32_v_f32m1(top, vl);
            vfloat32m1_t v_pivot = __riscv_vle32_v_f32m1(pivot, vl);
            __riscv_vse32_v_f32m1(top, v_pivot, vl);
            __riscv_vse32_v_f32m1(pivot, v_top, vl);
            c += (int)vl;
        }
    }

    int i = 1;
    int j = rows - 1;

    while (i <= j) {
        while (i <= j) {
            int left_base = i * cols;
            float *left_row = matrix + left_base;
            vfloat32m1_t vsum_left = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
            c = 0;
            while (c < cols) {
                unsigned long vl = __riscv_vsetvl_e32m1((unsigned long)(cols - c));
                vfloat32m1_t v = __riscv_vle32_v_f32m1(left_row + c, vl);
                vfloat32m1_t vsq = __riscv_vfmul_vv_f32m1(v, v, vl);
                vsum_left = __riscv_vfadd_vv_f32m1(vsum_left, vsq, vl);
                c += (int)vl;
            }
            vfloat32m1_t vred_left = __riscv_vfredusum_vs_f32m1_f32m1(vsum_left, vzero, vlmax);
            float e_left = __riscv_vfmv_f_s_f32m1_f32(vred_left);
            if (e_left > pivot_energy) {
                break;
            }
            i++;
        }

        while (i <= j) {
            int right_base = j * cols;
            float *right_row = matrix + right_base;
            vfloat32m1_t vsum_right = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
            c = 0;
            while (c < cols) {
                unsigned long vl = __riscv_vsetvl_e32m1((unsigned long)(cols - c));
                vfloat32m1_t v = __riscv_vle32_v_f32m1(right_row + c, vl);
                vfloat32m1_t vsq = __riscv_vfmul_vv_f32m1(v, v, vl);
                vsum_right = __riscv_vfadd_vv_f32m1(vsum_right, vsq, vl);
                c += (int)vl;
            }
            vfloat32m1_t vred_right = __riscv_vfredusum_vs_f32m1_f32m1(vsum_right, vzero, vlmax);
            float e_right = __riscv_vfmv_f_s_f32m1_f32(vred_right);
            if (e_right <= pivot_energy) {
                break;
            }
            j--;
        }

        if (i < j) {
            int left_base = i * cols;
            int right_base = j * cols;
            c = 0;
            while (c < cols) {
                unsigned long vl = __riscv_vsetvl_e32m1((unsigned long)(cols - c));
                float *left_row = matrix + left_base + c;
                float *right_row = matrix + right_base + c;
                vfloat32m1_t v_left = __riscv_vle32_v_f32m1(left_row, vl);
                vfloat32m1_t v_right = __riscv_vle32_v_f32m1(right_row, vl);
                __riscv_vse32_v_f32m1(left_row, v_right, vl);
                __riscv_vse32_v_f32m1(right_row, v_left, vl);
                c += (int)vl;
            }
            i++;
            j--;
        }
    }

    c = 0;
    int final_base = j * cols;
    while (c < cols) {
        unsigned long vl = __riscv_vsetvl_e32m1((unsigned long)(cols - c));
        float *top = matrix + c;
        float *dst = matrix + final_base + c;
        vfloat32m1_t v_top = __riscv_vle32_v_f32m1(top, vl);
        vfloat32m1_t v_dst = __riscv_vle32_v_f32m1(dst, vl);
        __riscv_vse32_v_f32m1(top, v_dst, vl);
        __riscv_vse32_v_f32m1(dst, v_top, vl);
        c += (int)vl;
    }

    return j;
}
