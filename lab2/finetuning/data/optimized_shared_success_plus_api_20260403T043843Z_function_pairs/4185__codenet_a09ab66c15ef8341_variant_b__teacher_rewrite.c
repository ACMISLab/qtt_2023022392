/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4185
 * Dataset record id: teacher::codenet_a09ab66c15ef8341_variant_b::grounded_direct_v1
 * sample_id: codenet_a09ab66c15ef8341_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
 * profile_bucket: vec1d_int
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
int matrix_power_apply_vector(const int *matrix, const int *input, int *output, int n, unsigned int exp) {
    if (matrix == 0 || input == 0 || output == 0 || n <= 0) {
        return -1;
    }

    int base[n * n];
    int squared[n * n];
    int acc[n];
    int temp[n];

    int idx = 0;
    while (idx < n * n) {
        base[idx] = matrix[idx];
        idx++;
    }

    int i = 0;
    while (i < n) {
        acc[i] = input[i];
        i++;
    }

    while (exp != 0u) {
        if ((exp & 1u) != 0u) {
            i = 0;
            while (i < n) {
                long long sum = 0;
                int j = 0;
                while (j < n) {
                    sum += (long long)base[i * n + j] * (long long)acc[j];
                    j++;
                }
                temp[i] = (int)sum;
                i++;
            }

            i = 0;
            while (i < n) {
                acc[i] = temp[i];
                i++;
            }
        }

        i = 0;
        while (i < n) {
            int j = 0;
            while (j < n) {
                long long sum = 0;
                int k = 0;
                while (k < n) {
                    sum += (long long)base[i * n + k] * (long long)base[k * n + j];
                    k++;
                }
                squared[i * n + j] = (int)sum;
                j++;
            }
            i++;
        }

        idx = 0;
        while (idx < n * n) {
            base[idx] = squared[idx];
            idx++;
        }

        exp >>= 1;
    }

    i = 0;
    while (i < n) {
        output[i] = acc[i];
        i++;
    }

    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int matrix_power_apply_vector(const int *matrix, const int *input, int *output, int n, unsigned int exp)
{
    if (matrix == 0 || input == 0 || output == 0 || n <= 0) {
        return -1;
    }

    int nn = n * n;
    int base[nn];
    int squared[nn];
    int acc[n];
    int temp[n];

    for (int idx = 0; idx < nn;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(nn - idx));
        vint32m1_t v = __riscv_vle32_v_i32m1(matrix + idx, vl);
        __riscv_vse32_v_i32m1(base + idx, v, vl);
        idx += (int)vl;
    }

    for (int i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t v = __riscv_vle32_v_i32m1(input + i, vl);
        __riscv_vse32_v_i32m1(acc + i, v, vl);
        i += (int)vl;
    }

    ptrdiff_t row_stride_bytes = (ptrdiff_t)n * (ptrdiff_t)sizeof(int);

    while (exp != 0u) {
        if ((exp & 1u) != 0u) {
            for (int i = 0; i < n;) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
                vint64m2_t vsum = __riscv_vmv_v_x_i64m2(0, vl);

                for (int k = 0; k < n; ++k) {
                    vint32m1_t vcol = __riscv_vlse32_v_i32m1(base + (ptrdiff_t)i * (ptrdiff_t)n + k, row_stride_bytes, vl);
                    vint64m2_t prod = __riscv_vwmul_vx_i64m2(vcol, acc[k], vl);
                    vsum = __riscv_vadd_vv_i64m2(vsum, prod, vl);
                }

                vint32m1_t vres = __riscv_vnsra_wx_i32m1(vsum, 0, vl);
                __riscv_vse32_v_i32m1(temp + i, vres, vl);
                i += (int)vl;
            }

            for (int i = 0; i < n;) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
                vint32m1_t v = __riscv_vle32_v_i32m1(temp + i, vl);
                __riscv_vse32_v_i32m1(acc + i, v, vl);
                i += (int)vl;
            }
        }

        for (int i = 0; i < n; ++i) {
            int *out_row = squared + i * n;
            int base_i = i * n;

            for (int j = 0; j < n;) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(n - j));
                vint64m2_t vsum = __riscv_vmv_v_x_i64m2(0, vl);

                for (int k = 0; k < n; ++k) {
                    vint32m1_t vb = __riscv_vle32_v_i32m1(base + (ptrdiff_t)k * (ptrdiff_t)n + j, vl);
                    vint64m2_t prod = __riscv_vwmul_vx_i64m2(vb, base[base_i + k], vl);
                    vsum = __riscv_vadd_vv_i64m2(vsum, prod, vl);
                }

                vint32m1_t vout = __riscv_vnsra_wx_i32m1(vsum, 0, vl);
                __riscv_vse32_v_i32m1(out_row + j, vout, vl);
                j += (int)vl;
            }
        }

        for (int idx = 0; idx < nn;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(nn - idx));
            vint32m1_t v = __riscv_vle32_v_i32m1(squared + idx, vl);
            __riscv_vse32_v_i32m1(base + idx, v, vl);
            idx += (int)vl;
        }

        exp >>= 1;
    }

    for (int i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t v = __riscv_vle32_v_i32m1(acc + i, vl);
        __riscv_vse32_v_i32m1(output + i, v, vl);
        i += (int)vl;
    }

    return 0;
}
