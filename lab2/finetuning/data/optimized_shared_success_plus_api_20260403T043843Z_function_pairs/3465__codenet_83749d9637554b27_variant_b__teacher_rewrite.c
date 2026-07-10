/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3465
 * Dataset record id: teacher::codenet_83749d9637554b27_variant_b::grounded_direct_v1
 * sample_id: codenet_83749d9637554b27_variant_b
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
int prune_matrix_columns_by_l1(float *mat, int rows, int cols, float min_l1) {
    if (!mat || rows <= 0 || cols <= 0) {
        return 0;
    }

    int stride = cols;
    int logical_cols = cols;
    int c = 0;

    while (c < logical_cols) {
        float l1 = 0.0f;
        for (int r = 0; r < rows; ++r) {
            float v = mat[r * stride + c];
            l1 += (v >= 0.0f) ? v : -v;
        }

        if (l1 < min_l1) {
            for (int r = 0; r < rows; ++r) {
                int base = r * stride;
                for (int k = c; k < logical_cols - 1; ++k) {
                    mat[base + k] = mat[base + k + 1];
                }
            }
            --logical_cols;
        } else {
            ++c;
        }
    }

    return logical_cols;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int prune_matrix_columns_by_l1(float *mat, int rows, int cols, float min_l1)
{
    if (!mat || rows <= 0 || cols <= 0) {
        return 0;
    }

    int stride = cols;
    int logical_cols = cols;
    int c = 0;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(float);

    while (c < logical_cols) {
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
        vfloat32m1_t vacc = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);

        int r = 0;
        int step = (int)vlmax;
        while (r + step <= rows) {
            const float *col_ptr = mat + (ptrdiff_t)r * stride + c;
            vfloat32m1_t vv = __riscv_vlse32_v_f32m1(col_ptr, byte_stride, vlmax);
            vv = __riscv_vfabs_v_f32m1(vv, vlmax);
            vacc = __riscv_vfadd_vv_f32m1(vacc, vv, vlmax);
            r += step;
        }

        int rem_rows = rows - r;
        if (rem_rows > 0) {
            float tmp[vlmax];
            for (int t = 0; t < rem_rows; ++t) {
                float v = mat[((ptrdiff_t)r + t) * stride + c];
                tmp[t] = (v >= 0.0f) ? v : -v;
            }
            for (int t = rem_rows; t < step; ++t) {
                tmp[t] = 0.0f;
            }
            vfloat32m1_t vv = __riscv_vle32_v_f32m1((const float *)tmp, vlmax);
            vacc = __riscv_vfadd_vv_f32m1(vacc, vv, vlmax);
        }

        vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
        vfloat32m1_t red = __riscv_vfredusum_vs_f32m1_f32m1(vacc, vzero, vlmax);
        float lane0[1];
        __riscv_vse32_v_f32m1(lane0, red, 1);
        float l1 = lane0[0];

        if (l1 < min_l1) {
            for (int rr = 0; rr < rows; ++rr) {
                int base = rr * stride;
                int k = c;
                int rem = (logical_cols - 1) - c;

                while (rem > 0) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)rem);
                    float *dst = mat + base + k;
                    const float *src = dst + 1;
                    vfloat32m1_t vsrc = __riscv_vle32_v_f32m1(src, vl);
                    vsrc = __riscv_vfadd_vf_f32m1(vsrc, 0.0f, vl);
                    __riscv_vse32_v_f32m1(dst, vsrc, vl);

                    int step = (int)vl;
                    k += step;
                    rem -= step;
                }
            }
            --logical_cols;
        } else {
            ++c;
        }
    }

    return logical_cols;
}
