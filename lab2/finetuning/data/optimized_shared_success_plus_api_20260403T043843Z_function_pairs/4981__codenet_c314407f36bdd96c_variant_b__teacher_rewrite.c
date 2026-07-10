/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4981
 * Dataset record id: teacher::codenet_c314407f36bdd96c_variant_b::grounded_direct_v1
 * sample_id: codenet_c314407f36bdd96c_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
void partition_and_blur_rows(int rows, int cols, float mat[rows][cols], float pivot)
{
    if (rows <= 0 || cols <= 0) {
        return;
    }

    int b = 0;
    int c = rows - 1;
    int mid = cols / 2;

    while (b <= c) {
        while (b <= c) {
            float lv = mat[b][mid];
            if (mid > 0) {
                lv += mat[b][mid - 1];
            }
            if (mid + 1 < cols) {
                lv += mat[b][mid + 1];
            }
            if (lv >= pivot) {
                break;
            }
            b++;
        }

        while (b <= c) {
            float rv = mat[c][mid];
            if (mid > 0) {
                rv += mat[c][mid - 1];
            }
            if (mid + 1 < cols) {
                rv += mat[c][mid + 1];
            }
            if (rv < pivot) {
                break;
            }
            c--;
        }

        if (b > c) {
            break;
        }

        int j = 0;
        while (j < cols) {
            float tmp = mat[b][j];
            mat[b][j] = mat[c][j];
            mat[c][j] = tmp;
            j++;
        }

        b++;
        c--;
    }

    int i = 0;
    while (i + 1 < rows) {
        int j = 0;
        while (j + 1 < cols) {
            float block_sum = mat[i][j] + mat[i][j + 1] + mat[i + 1][j] + mat[i + 1][j + 1];
            mat[i][j] = 0.25f * block_sum;
            j++;
        }
        i++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void partition_and_blur_rows(int rows, int cols, float mat[rows][cols], float pivot)
{
    if (rows <= 0 || cols <= 0) {
        return;
    }

    int b = 0;
    int c = rows - 1;
    int mid = cols / 2;

    while (b <= c) {
        while (b <= c) {
            float lv = mat[b][mid];
            if (mid > 0) {
                lv += mat[b][mid - 1];
            }
            if (mid + 1 < cols) {
                lv += mat[b][mid + 1];
            }
            if (lv >= pivot) {
                break;
            }
            b++;
        }

        while (b <= c) {
            float rv = mat[c][mid];
            if (mid > 0) {
                rv += mat[c][mid - 1];
            }
            if (mid + 1 < cols) {
                rv += mat[c][mid + 1];
            }
            if (rv < pivot) {
                break;
            }
            c--;
        }

        if (b > c) {
            break;
        }

        int j = 0;
        float *row_b = mat[b];
        float *row_c = mat[c];
        while (j < cols) {
            size_t vl = __riscv_vsetvl_e32m8((size_t)(cols - j));
            vfloat32m8_t vb = __riscv_vle32_v_f32m8(row_b + j, vl);
            vfloat32m8_t vc = __riscv_vle32_v_f32m8(row_c + j, vl);
            __riscv_vse32_v_f32m8(row_b + j, vc, vl);
            __riscv_vse32_v_f32m8(row_c + j, vb, vl);
            j += (int)vl;
        }

        b++;
        c--;
    }

    int i = 0;
    while (i + 1 < rows) {
        float *row0 = mat[i];
        float *row1 = mat[i + 1];
        int j = 0;
        while (j + 1 < cols) {
            size_t vl = __riscv_vsetvl_e32m8((size_t)(cols - j - 1));
            vfloat32m8_t r0j = __riscv_vle32_v_f32m8(row0 + j, vl);
            vfloat32m8_t r0j1 = __riscv_vle32_v_f32m8(row0 + j + 1, vl);
            vfloat32m8_t r1j = __riscv_vle32_v_f32m8(row1 + j, vl);
            vfloat32m8_t r1j1 = __riscv_vle32_v_f32m8(row1 + j + 1, vl);

            vfloat32m8_t block_sum = __riscv_vfadd_vv_f32m8(r0j, r0j1, vl);
            block_sum = __riscv_vfadd_vv_f32m8(block_sum, r1j, vl);
            block_sum = __riscv_vfadd_vv_f32m8(block_sum, r1j1, vl);
            vfloat32m8_t out = __riscv_vfmul_vf_f32m8(block_sum, 0.25f, vl);

            __riscv_vse32_v_f32m8(row0 + j, out, vl);
            j += (int)vl;
        }
        i++;
    }
}
