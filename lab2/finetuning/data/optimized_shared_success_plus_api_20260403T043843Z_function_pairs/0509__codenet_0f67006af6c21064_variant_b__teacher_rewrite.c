/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0509
 * Dataset record id: teacher::codenet_0f67006af6c21064_variant_b::grounded_direct_v1
 * sample_id: codenet_0f67006af6c21064_variant_b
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
int sieve_style_block_accumulate(const int *matrix, int rows, int cols, int *out) {
    if (matrix == 0 || out == 0 || rows < 2 || cols < 2) {
        return 0;
    }

    int total = rows * cols;
    for (int t = 0; t < total; ++t) {
        out[t] = 0;
    }

    int diag_limit = rows < cols ? rows : cols;
    int updated = 0;

    for (int i = 3; i < diag_limit - 1; i += 2) {
        int pivot_idx = i * cols + i;
        if (matrix[pivot_idx] > 0) {
            int neighborhood = 0;
            for (int r = i - 1; r <= i + 1; ++r) {
                int base = r * cols + (i - 1);
                neighborhood += matrix[base] + matrix[base + 1] + matrix[base + 2];
            }
            out[pivot_idx] = neighborhood;
            ++updated;

            for (long j = (long)i * (long)i; j < rows - 1; j += i) {
                int row_base = (int)j * cols;
                for (int k = i; k < cols - 1; k += i) {
                    int idx = row_base + k;
                    int block_sum = matrix[idx] + matrix[idx + 1]
                                  + matrix[idx + cols] + matrix[idx + cols + 1];
                    out[idx] += block_sum;
                    ++updated;
                }
            }
        }
    }

    return updated;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int sieve_style_block_accumulate(const int *matrix, int rows, int cols, int *out)
{
    if (matrix == 0 || out == 0 || rows < 2 || cols < 2) {
        return 0;
    }

    int total = rows * cols;
    for (int t = 0; t < total; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(total - t));
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(out + t, vzero, vl);
        t += (int)vl;
    }

    int diag_limit = rows < cols ? rows : cols;
    int updated = 0;

    for (int i = 3; i < diag_limit - 1; i += 2) {
        int pivot_idx = i * cols + i;
        if (matrix[pivot_idx] > 0) {
            int neighborhood = 0;
            for (int r = i - 1; r <= i + 1; ++r) {
                const int *p = matrix + r * cols + (i - 1);
                neighborhood += p[0] + p[1] + p[2];
            }
            out[pivot_idx] = neighborhood;
            ++updated;

            for (long j = (long)i * (long)i; j < rows - 1; j += i) {
                int row_base = (int)j * cols;
                ptrdiff_t byte_stride = (ptrdiff_t)i * (ptrdiff_t)sizeof(int);

                for (int k = i; k < cols - 1; ) {
                    int remaining = ((cols - 2) - k) / i + 1;
                    size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);

                    const int *top = matrix + row_base + k;
                    const int *bottom = top + cols;

                    vint32m1_t v0 = __riscv_vlse32_v_i32m1(top, byte_stride, vl);
                    vint32m1_t v1 = __riscv_vlse32_v_i32m1(top + 1, byte_stride, vl);
                    vint32m1_t v2 = __riscv_vlse32_v_i32m1(bottom, byte_stride, vl);
                    vint32m1_t v3 = __riscv_vlse32_v_i32m1(bottom + 1, byte_stride, vl);

                    vint32m1_t vsum = __riscv_vadd_vv_i32m1(v0, v1, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, v2, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, v3, vl);

                    int *out_block = out + row_base + k;
                    vint32m1_t vold = __riscv_vlse32_v_i32m1(out_block, byte_stride, vl);
                    vint32m1_t vnew = __riscv_vadd_vv_i32m1(vold, vsum, vl);
                    __riscv_vsse32_v_i32m1(out_block, byte_stride, vnew, vl);

                    updated += (int)vl;
                    k += i * (int)vl;
                }
            }
        }
    }

    return updated;
}
