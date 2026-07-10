/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3868
 * Dataset record id: teacher::codenet_93e3b57e735fadeb_variant_b::grounded_direct_v1
 * sample_id: codenet_93e3b57e735fadeb_variant_b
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
void blocked_matrix_multiply(const int *a, const int *b, long long *c, int rows, int inner, int cols, int block_size) {
    if (block_size < 1) {
        block_size = 1;
    }

    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) {
            c[i * cols + j] = 0;
        }
    }

    for (int ii = 0; ii < rows; ii += block_size) {
        int i_end = ii + block_size;
        if (i_end > rows) i_end = rows;

        for (int kk = 0; kk < inner; kk += block_size) {
            int k_end = kk + block_size;
            if (k_end > inner) k_end = inner;

            for (int jj = 0; jj < cols; jj += block_size) {
                int j_end = jj + block_size;
                if (j_end > cols) j_end = cols;

                for (int i = ii; i < i_end; ++i) {
                    const int *a_row = a + i * inner;
                    long long *c_row = c + i * cols;

                    for (int k = kk; k < k_end; ++k) {
                        int a_val = a_row[k];
                        const int *b_row = b + k * cols;

                        for (int j = jj; j < j_end; ++j) {
                            c_row[j] += (long long)a_val * (long long)b_row[j];
                        }
                    }
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void blocked_matrix_multiply(const int *a, const int *b, long long *c, int rows, int inner, int cols, int block_size)
{
    if (block_size < 1) {
        block_size = 1;
    }

    for (int i = 0; i < rows; ++i) {
        long long *c_row = c + (long long)i * cols;
        int j = 0;
        while (j < cols) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(cols - j));
            vint64m1_t vz = __riscv_vmv_v_x_i64m1(0, vl);
            __riscv_vse64_v_i64m1((int64_t *)(c_row + j), vz, vl);
            j += (int)vl;
        }
    }

    for (int ii = 0; ii < rows; ii += block_size) {
        int i_end = ii + block_size;
        if (i_end > rows) i_end = rows;

        for (int kk = 0; kk < inner; kk += block_size) {
            int k_end = kk + block_size;
            if (k_end > inner) k_end = inner;

            for (int jj = 0; jj < cols; jj += block_size) {
                int j_end = jj + block_size;
                if (j_end > cols) j_end = cols;

                for (int i = ii; i < i_end; ++i) {
                    const int *a_row = a + (long long)i * inner;
                    long long *c_row = c + (long long)i * cols;

                    for (int k = kk; k < k_end; ++k) {
                        int32_t a_val = (int32_t)a_row[k];
                        const int *b_row = b + (long long)k * cols;

                        int j = jj;
                        while (j < j_end) {
                            unsigned long vl = __riscv_vsetvl_e32m1((unsigned long)(j_end - j));
                            vint32m1_t vb = __riscv_vle32_v_i32m1((const int32_t *)(b_row + j), vl);
                            vint64m2_t vprod = __riscv_vwmul_vx_i64m2(vb, a_val, vl);

                            __riscv_vsetvl_e64m2(vl);
                            vint64m2_t vc = __riscv_vle64_v_i64m2((const int64_t *)(c_row + j), vl);
                            vc = __riscv_vadd_vv_i64m2(vc, vprod, vl);
                            __riscv_vse64_v_i64m2((int64_t *)(c_row + j), vc, vl);

                            j += (int)vl;
                        }
                    }
                }
            }
        }
    }
}
