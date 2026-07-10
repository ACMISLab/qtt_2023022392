/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3947
 * Dataset record id: teacher::codenet_96caaf003edd70e6_variant_b::grounded_direct_v1
 * sample_id: codenet_96caaf003edd70e6_variant_b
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
int sorted_matrix_laplacian(const int *matrix, int rows, int cols, int *lap) {
    int i, j;
    if (!matrix || !lap || rows <= 0 || cols <= 0) {
        return 0;
    }

    for (i = 0; i < rows * cols; ++i) {
        lap[i] = 0;
    }

    for (i = 0; i < rows; ++i) {
        const int *row = matrix + i * cols;
        for (j = 1; j < cols; ++j) {
            if (row[j] < row[j - 1]) {
                return 0;
            }
        }
    }

    for (j = 0; j < cols; ++j) {
        for (i = 1; i < rows; ++i) {
            if (matrix[i * cols + j] < matrix[(i - 1) * cols + j]) {
                return 0;
            }
        }
    }

    for (i = 1; i + 1 < rows; ++i) {
        const int *prev = matrix + (i - 1) * cols;
        const int *cur = matrix + i * cols;
        const int *next = matrix + (i + 1) * cols;
        int *out = lap + i * cols;

        for (j = 1; j + 1 < cols; ++j) {
            out[j] = prev[j] + next[j] + cur[j - 1] + cur[j + 1] - 4 * cur[j];
        }
    }

    return 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int sorted_matrix_laplacian(const int *matrix, int rows, int cols, int *lap)
{
    int i, j;
    if (!matrix || !lap || rows <= 0 || cols <= 0) {
        return 0;
    }

    {
        int total = rows * cols;
        int idx = 0;
        while (idx < total) {
            size_t vl = __riscv_vsetvl_e32m8((size_t)(total - idx));
            vint32m8_t vz = __riscv_vmv_v_x_i32m8(0, vl);
            __riscv_vse32_v_i32m8((int32_t *)(lap + idx), vz, vl);
            idx += (int)vl;
        }
    }

    for (i = 0; i < rows; ++i) {
        const int *row = matrix + i * cols;
        for (j = 1; j < cols; ++j) {
            if (row[j] < row[j - 1]) {
                return 0;
            }
        }
    }

    for (j = 0; j < cols; ++j) {
        for (i = 1; i < rows; ++i) {
            if (matrix[i * cols + j] < matrix[(i - 1) * cols + j]) {
                return 0;
            }
        }
    }

    for (i = 1; i + 1 < rows; ++i) {
        const int *prev = matrix + (i - 1) * cols;
        const int *cur = matrix + i * cols;
        const int *next = matrix + (i + 1) * cols;
        int *out = lap + i * cols;
        int inner = cols - 2;
        int k = 0;

        while (k < inner) {
            size_t vl = __riscv_vsetvl_e32m4((size_t)(inner - k));

            vint32m4_t vprev = __riscv_vle32_v_i32m4((const int32_t *)(prev + 1 + k), vl);
            vint32m4_t vnext = __riscv_vle32_v_i32m4((const int32_t *)(next + 1 + k), vl);
            vint32m4_t vleft = __riscv_vle32_v_i32m4((const int32_t *)(cur + k), vl);
            vint32m4_t vright = __riscv_vle32_v_i32m4((const int32_t *)(cur + 2 + k), vl);
            vint32m4_t vcur = __riscv_vle32_v_i32m4((const int32_t *)(cur + 1 + k), vl);

            vint32m4_t vsum = __riscv_vadd_vv_i32m4(vprev, vnext, vl);
            vsum = __riscv_vadd_vv_i32m4(vsum, vleft, vl);
            vsum = __riscv_vadd_vv_i32m4(vsum, vright, vl);

            vint32m4_t vneg4cur = __riscv_vmul_vx_i32m4(vcur, -4, vl);
            vint32m4_t vout = __riscv_vadd_vv_i32m4(vsum, vneg4cur, vl);

            __riscv_vse32_v_i32m4((int32_t *)(out + 1 + k), vout, vl);
            k += (int)vl;
        }
    }

    return 1;
}
