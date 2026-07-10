/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1308
 * Dataset record id: teacher::codenet_2e981e1268ea124f_variant_b::grounded_direct_v1
 * sample_id: codenet_2e981e1268ea124f_variant_b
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
int gauss_jordan_partial_pivot(int n, float a[n][n + 1], float x[n])
{
    int col, row, k;

    for (col = 0; col < n; ++col)
    {
        int pivot = col;
        float max_abs = a[col][col] < 0.0f ? -a[col][col] : a[col][col];

        for (row = col + 1; row < n; ++row)
        {
            float v = a[row][col];
            float av = v < 0.0f ? -v : v;
            if (av > max_abs)
            {
                max_abs = av;
                pivot = row;
            }
        }

        if (max_abs < 1e-7f)
        {
            return 0;
        }

        if (pivot != col)
        {
            for (k = col; k <= n; ++k)
            {
                float tmp = a[col][k];
                a[col][k] = a[pivot][k];
                a[pivot][k] = tmp;
            }
        }

        {
            float inv_diag = 1.0f / a[col][col];
            for (k = col; k <= n; ++k)
            {
                a[col][k] *= inv_diag;
            }
        }

        for (int block = 0; block < n; block += 2)
        {
            int stop = block + 2;
            if (stop > n)
            {
                stop = n;
            }

            for (row = block; row < stop; ++row)
            {
                if (row == col)
                {
                    continue;
                }

                {
                    float factor = a[row][col];
                    if (factor == 0.0f)
                    {
                        continue;
                    }

                    for (k = col; k <= n; ++k)
                    {
                        a[row][k] -= factor * a[col][k];
                    }
                }
            }
        }
    }

    for (row = 0; row < n; ++row)
    {
        x[row] = a[row][n];
    }

    return 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int gauss_jordan_partial_pivot(int n, float a[n][n + 1], float x[n])
{
    int col, row, k;
    const int n1 = n + 1;

    for (col = 0; col < n; ++col)
    {
        int pivot = col;
        float max_abs = a[col][col] < 0.0f ? -a[col][col] : a[col][col];

        for (row = col + 1; row < n; ++row)
        {
            float v = a[row][col];
            float av = v < 0.0f ? -v : v;
            if (av > max_abs)
            {
                max_abs = av;
                pivot = row;
            }
        }

        if (max_abs < 1e-7f)
        {
            return 0;
        }

        if (pivot != col)
        {
            float *rowc = a[col];
            float *rowp = a[pivot];
            k = col;
            int remaining = n1 - k;
            while (remaining > 0)
            {
                size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                vfloat32m1_t v_col = __riscv_vle32_v_f32m1(&rowc[k], vl);
                vfloat32m1_t v_piv = __riscv_vle32_v_f32m1(&rowp[k], vl);
                __riscv_vse32_v_f32m1(&rowc[k], v_piv, vl);
                __riscv_vse32_v_f32m1(&rowp[k], v_col, vl);
                k += (int)vl;
                remaining -= (int)vl;
            }
        }

        {
            float *rowc = a[col];
            float inv_diag = 1.0f / rowc[col];
            k = col;
            int remaining = n1 - k;
            while (remaining > 0)
            {
                size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                vfloat32m1_t v_row = __riscv_vle32_v_f32m1(&rowc[k], vl);
                v_row = __riscv_vfmul_vf_f32m1(v_row, inv_diag, vl);
                __riscv_vse32_v_f32m1(&rowc[k], v_row, vl);
                k += (int)vl;
                remaining -= (int)vl;
            }
        }

        for (int block = 0; block < n; block += 2)
        {
            float *rowc = a[col];
            int stop = block + 2;
            if (stop > n)
            {
                stop = n;
            }

            for (row = block; row < stop; ++row)
            {
                if (row == col)
                {
                    continue;
                }

                {
                    float *rowr = a[row];
                    float factor = rowr[col];
                    if (factor == 0.0f)
                    {
                        continue;
                    }

                    float neg_factor = -factor;
                    k = col;
                    int remaining = n1 - k;
                    while (remaining > 0)
                    {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                        vfloat32m1_t v_dst = __riscv_vle32_v_f32m1(&rowr[k], vl);
                        vfloat32m1_t v_src = __riscv_vle32_v_f32m1(&rowc[k], vl);
                        vfloat32m1_t v_mul = __riscv_vfmul_vf_f32m1(v_src, neg_factor, vl);
                        v_dst = __riscv_vfadd_vv_f32m1(v_dst, v_mul, vl);
                        __riscv_vse32_v_f32m1(&rowr[k], v_dst, vl);
                        k += (int)vl;
                        remaining -= (int)vl;
                    }
                }
            }
        }
    }

    for (row = 0; row < n; ++row)
    {
        x[row] = a[row][n];
    }

    return 1;
}
