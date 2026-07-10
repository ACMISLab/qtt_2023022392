/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2199
 * Dataset record id: teacher::codenet_50001d200a0f20dd_variant_b::grounded_direct_v1
 * sample_id: codenet_50001d200a0f20dd_variant_b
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
int matrix_neighborhood_zprofile(const int *mat, int rows, int cols, int *signature, int *z_out) {
    if (!mat || !signature || !z_out || rows < 3 || cols < 3) {
        return 0;
    }

    int n = (rows - 2) * (cols - 2);
    int p = 0;
    int r = 1;
    while (r < rows - 1) {
        int c = 1;
        while (c < cols - 1) {
            int sum = 0;
            int dr = -1;
            while (dr <= 1) {
                int dc = -1;
                int base = (r + dr) * cols;
                while (dc <= 1) {
                    sum += mat[base + (c + dc)];
                    dc++;
                }
                dr++;
            }
            signature[p++] = sum;
            c++;
        }
        r++;
    }

    z_out[0] = n;
    int left = 0;
    int right = 0;
    int i = 1;
    while (i < n) {
        int matched = 0;
        if (i <= right) {
            int mirror = i - left;
            int room = right - i + 1;
            matched = z_out[mirror] < room ? z_out[mirror] : room;
        }

        while (i + matched < n && signature[matched] == signature[i + matched]) {
            matched++;
        }

        z_out[i] = matched;
        if (i + matched - 1 > right) {
            left = i;
            right = i + matched - 1;
        }
        i++;
    }

    return n;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int matrix_neighborhood_zprofile(const int *mat, int rows, int cols, int *signature, int *z_out)
{
    if (!mat || !signature || !z_out || rows < 3 || cols < 3) {
        return 0;
    }

    int inner_cols = cols - 2;
    int n = (rows - 2) * inner_cols;
    int p = 0;

    for (int r = 1; r < rows - 1; ++r) {
        const int32_t *row0 = (const int32_t *)mat + (r - 1) * cols;
        const int32_t *row1 = (const int32_t *)mat + r * cols;
        const int32_t *row2 = (const int32_t *)mat + (r + 1) * cols;
        int32_t *sig_row = (int32_t *)signature + p;

        int j = 0;
        while (j < inner_cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(inner_cols - j));

            vint32m1_t r0l = __riscv_vle32_v_i32m1(row0 + j, vl);
            vint32m1_t r0m = __riscv_vle32_v_i32m1(row0 + j + 1, vl);
            vint32m1_t r0r = __riscv_vle32_v_i32m1(row0 + j + 2, vl);

            vint32m1_t r1l = __riscv_vle32_v_i32m1(row1 + j, vl);
            vint32m1_t r1m = __riscv_vle32_v_i32m1(row1 + j + 1, vl);
            vint32m1_t r1r = __riscv_vle32_v_i32m1(row1 + j + 2, vl);

            vint32m1_t r2l = __riscv_vle32_v_i32m1(row2 + j, vl);
            vint32m1_t r2m = __riscv_vle32_v_i32m1(row2 + j + 1, vl);
            vint32m1_t r2r = __riscv_vle32_v_i32m1(row2 + j + 2, vl);

            vint32m1_t sum0 = __riscv_vadd_vv_i32m1(r0l, r0m, vl);
            sum0 = __riscv_vadd_vv_i32m1(sum0, r0r, vl);

            vint32m1_t sum1 = __riscv_vadd_vv_i32m1(r1l, r1m, vl);
            sum1 = __riscv_vadd_vv_i32m1(sum1, r1r, vl);

            vint32m1_t sum2 = __riscv_vadd_vv_i32m1(r2l, r2m, vl);
            sum2 = __riscv_vadd_vv_i32m1(sum2, r2r, vl);

            vint32m1_t sum = __riscv_vadd_vv_i32m1(sum0, sum1, vl);
            sum = __riscv_vadd_vv_i32m1(sum, sum2, vl);

            __riscv_vse32_v_i32m1(sig_row + j, sum, vl);
            j += (int)vl;
        }

        p += inner_cols;
    }

    z_out[0] = n;
    int left = 0;
    int right = 0;
    for (int i = 1; i < n; ++i) {
        int matched = 0;
        if (i <= right) {
            int mirror = i - left;
            int room = right - i + 1;
            matched = z_out[mirror] < room ? z_out[mirror] : room;
        }

        while (i + matched < n && signature[matched] == signature[i + matched]) {
            matched++;
        }

        z_out[i] = matched;
        if (i + matched - 1 > right) {
            left = i;
            right = i + matched - 1;
        }
    }

    return n;
}
