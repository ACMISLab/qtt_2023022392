/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1402
 * Dataset record id: teacher::codenet_3267a2f8dbba8425_variant_b::grounded_direct_v1
 * sample_id: codenet_3267a2f8dbba8425_variant_b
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
int blocked_matmul_i32(const int *a, const int *b, int *c,
                       int rows, int cols, int inner,
                       int a_stride, int b_stride, int c_stride,
                       int block)
{
    int ii, jj, kk, i, j, k;

    if (!a || !b || !c || rows <= 0 || cols <= 0 || inner <= 0 || block <= 0) {
        return -1;
    }
    if (a_stride < inner || b_stride < cols || c_stride < cols) {
        return -1;
    }

    for (i = 0; i < rows; ++i) {
        for (j = 0; j < cols; ++j) {
            c[i * c_stride + j] = 0;
        }
    }

    for (ii = 0; ii < rows; ii += block) {
        int i_end = ii + block;
        if (i_end > rows) {
            i_end = rows;
        }

        for (kk = 0; kk < inner; kk += block) {
            int k_end = kk + block;
            if (k_end > inner) {
                k_end = inner;
            }

            for (jj = 0; jj < cols; jj += block) {
                int j_end = jj + block;
                if (j_end > cols) {
                    j_end = cols;
                }

                for (i = ii; i < i_end; ++i) {
                    const int *a_row = a + i * a_stride;
                    int *c_row = c + i * c_stride;

                    for (k = kk; k < k_end; ++k) {
                        int a_val = a_row[k];
                        const int *b_row = b + k * b_stride;

                        for (j = jj; j < j_end; ++j) {
                            c_row[j] += a_val * b_row[j];
                        }
                    }
                }
            }
        }
    }

    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int blocked_matmul_i32(const int *a, const int *b, int *c, int rows, int cols, int inner, int a_stride, int b_stride, int c_stride, int block)
{
    int ii, jj, kk, i, j, k;

    if (!a || !b || !c || rows <= 0 || cols <= 0 || inner <= 0 || block <= 0) {
        return -1;
    }
    if (a_stride < inner || b_stride < cols || c_stride < cols) {
        return -1;
    }

    for (i = 0; i < rows; ++i) {
        int *c_row = c + i * c_stride;
        j = 0;
        while (j < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - j));
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1((int32_t *)(c_row + j), vz, vl);
            j += (int)vl;
        }
    }

    for (ii = 0; ii < rows; ii += block) {
        int i_end = ii + block;
        if (i_end > rows) {
            i_end = rows;
        }

        for (kk = 0; kk < inner; kk += block) {
            int k_end = kk + block;
            if (k_end > inner) {
                k_end = inner;
            }

            for (jj = 0; jj < cols; jj += block) {
                int j_end = jj + block;
                if (j_end > cols) {
                    j_end = cols;
                }

                for (i = ii; i < i_end; ++i) {
                    const int *a_row = a + i * a_stride;
                    int *c_row = c + i * c_stride;

                    for (k = kk; k < k_end; ++k) {
                        int32_t a_val = (int32_t)a_row[k];
                        const int *b_row = b + k * b_stride;

                        j = jj;
                        while (j < j_end) {
                            size_t vl = __riscv_vsetvl_e32m1((size_t)(j_end - j));
                            vint32m1_t vc = __riscv_vle32_v_i32m1((const int32_t *)(c_row + j), vl);
                            vint32m1_t vb = __riscv_vle32_v_i32m1((const int32_t *)(b_row + j), vl);
                            vint32m1_t vp = __riscv_vmul_vx_i32m1(vb, a_val, vl);
                            vc = __riscv_vadd_vv_i32m1(vc, vp, vl);
                            __riscv_vse32_v_i32m1((int32_t *)(c_row + j), vc, vl);
                            j += (int)vl;
                        }
                    }
                }
            }
        }
    }

    return 0;
}
