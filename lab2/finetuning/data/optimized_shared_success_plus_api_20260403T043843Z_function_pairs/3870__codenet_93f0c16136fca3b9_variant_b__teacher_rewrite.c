/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3870
 * Dataset record id: teacher::codenet_93f0c16136fca3b9_variant_b::grounded_direct_v1
 * sample_id: codenet_93f0c16136fca3b9_variant_b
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
int count_weighted_neighborhoods(const int *matrix, int rows, int cols, int n) {
    int cnt = 0;

    if (matrix == 0 || rows < 3 || cols < 3) {
        return 0;
    }

    int r_limit = rows - 2;
    int c_limit = cols - 2;
    if (r_limit > 10) {
        r_limit = 10;
    }
    if (c_limit > 10) {
        c_limit = 10;
    }

    for (int i = 0; i < r_limit; ++i) {
        if (n >= 0 && i > n) {
            break;
        }

        for (int j = 0; j < c_limit; ++j) {
            if (n >= 0 && (i + j) > n) {
                break;
            }

            int sum = 0;

            for (int k = 0; k < 3; ++k) {
                int row_base = (i + k) * cols;

                for (int l = 0; l < 3; ++l) {
                    int weight = (k == 1 || l == 1) ? 1 : 2;
                    sum += matrix[row_base + j + l] * weight;

                    if (n >= 0 && sum > n) {
                        break;
                    }
                }

                if (n >= 0 && sum > n) {
                    break;
                }
            }

            if (sum == n) {
                cnt++;
            }
        }
    }

    return cnt;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_weighted_neighborhoods(const int *matrix, int rows, int cols, int n)
{
    int cnt = 0;

    if (matrix == 0 || rows < 3 || cols < 3) {
        return 0;
    }

    int r_limit = rows - 2;
    int c_limit = cols - 2;
    if (r_limit > 10) {
        r_limit = 10;
    }
    if (c_limit > 10) {
        c_limit = 10;
    }

    if (n < 0) {
        for (int i = 0; i < r_limit; ++i) {
            int j = 0;
            while (j < c_limit) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(c_limit - j));

                const int *row0 = matrix + i * cols + j;
                const int *row1 = matrix + (i + 1) * cols + j;
                const int *row2 = matrix + (i + 2) * cols + j;

                vint32m1_t r00 = __riscv_vle32_v_i32m1(row0, vl);
                vint32m1_t r01 = __riscv_vle32_v_i32m1(row0 + 1, vl);
                vint32m1_t r02 = __riscv_vle32_v_i32m1(row0 + 2, vl);

                vint32m1_t r10 = __riscv_vle32_v_i32m1(row1, vl);
                vint32m1_t r11 = __riscv_vle32_v_i32m1(row1 + 1, vl);
                vint32m1_t r12 = __riscv_vle32_v_i32m1(row1 + 2, vl);

                vint32m1_t r20 = __riscv_vle32_v_i32m1(row2, vl);
                vint32m1_t r21 = __riscv_vle32_v_i32m1(row2 + 1, vl);
                vint32m1_t r22 = __riscv_vle32_v_i32m1(row2 + 2, vl);

                vint32m1_t sum = __riscv_vmul_vx_i32m1(r00, 2, vl);
                sum = __riscv_vadd_vv_i32m1(sum, r01, vl);
                sum = __riscv_vadd_vv_i32m1(sum, __riscv_vmul_vx_i32m1(r02, 2, vl), vl);

                sum = __riscv_vadd_vv_i32m1(sum, r10, vl);
                sum = __riscv_vadd_vv_i32m1(sum, r11, vl);
                sum = __riscv_vadd_vv_i32m1(sum, r12, vl);

                sum = __riscv_vadd_vv_i32m1(sum, __riscv_vmul_vx_i32m1(r20, 2, vl), vl);
                sum = __riscv_vadd_vv_i32m1(sum, r21, vl);
                sum = __riscv_vadd_vv_i32m1(sum, __riscv_vmul_vx_i32m1(r22, 2, vl), vl);

                vbool32_t meq = __riscv_vmseq_vx_i32m1_b32(sum, n, vl);
                cnt += (int)__riscv_vcpop_m_b32(meq, vl);

                j += (int)vl;
            }
        }
        return cnt;
    }

    for (int i = 0; i < r_limit; ++i) {
        if (i > n) {
            break;
        }

        for (int j = 0; j < c_limit; ++j) {
            if ((i + j) > n) {
                break;
            }

            int sum = 0;

            for (int k = 0; k < 3; ++k) {
                int row_base = (i + k) * cols;

                for (int l = 0; l < 3; ++l) {
                    int weight = (k == 1 || l == 1) ? 1 : 2;
                    sum += matrix[row_base + j + l] * weight;

                    if (sum > n) {
                        break;
                    }
                }

                if (sum > n) {
                    break;
                }
            }

            if (sum == n) {
                cnt++;
            }
        }
    }

    return cnt;
}
