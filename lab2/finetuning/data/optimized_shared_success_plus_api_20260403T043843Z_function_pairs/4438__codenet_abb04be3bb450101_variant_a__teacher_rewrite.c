/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4438
 * Dataset record id: teacher::codenet_abb04be3bb450101_variant_a::grounded_direct_v1
 * sample_id: codenet_abb04be3bb450101_variant_a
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
int refine_strided_profile(int *values, int n, int stride, int limit)
{
    if (values == 0 || n <= 0) {
        return 0;
    }
    if (stride <= 0 || stride >= n) {
        stride = 1;
    }

    for (int pass = 0; pass < n - 1; ++pass) {
        int swapped = 0;
        for (int i = 0; i + stride < n; ++i) {
            int *left = values + i;
            int *right = values + i + stride;

            if (*left < *right) {
                int tmp = *left;
                *left = *right;
                *right = tmp;
                swapped = 1;
            }

            if (*right < *left - limit) {
                *right = *left - limit;
            }
        }
        if (!swapped) {
            break;
        }
    }

    int reduction = 0;
    for (int i = 0; i < n; i += stride) {
        if (values[i] > limit) {
            reduction += values[i] - limit;
        } else {
            reduction -= limit - values[i];
        }
    }

    return reduction;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int refine_strided_profile(int *values, int n, int stride, int limit)
{
    if (values == 0 || n <= 0) {
        return 0;
    }
    if (stride <= 0 || stride >= n) {
        stride = 1;
    }

    if (stride == 1) {
        for (int pass = 0; pass < n - 1; ++pass) {
            int swapped = 0;
            for (int i = 0; i + 1 < n; ++i) {
                int *left = values + i;
                int *right = values + i + 1;

                if (*left < *right) {
                    int tmp = *left;
                    *left = *right;
                    *right = tmp;
                    swapped = 1;
                }

                if (*right < *left - limit) {
                    *right = *left - limit;
                }
            }
            if (!swapped) {
                break;
            }
        }
    } else {
        int inner_count = n - stride;
        for (int pass = 0; pass < n - 1; ++pass) {
            int swapped = 0;
            for (int base = 0; base < inner_count;) {
                int block = inner_count - base;
                if (block > stride) {
                    block = stride;
                }

                size_t vl = __riscv_vsetvl_e32m1((size_t)block);
                vint32m1_t vleft = __riscv_vle32_v_i32m1(values + base, vl);
                vint32m1_t vright = __riscv_vle32_v_i32m1(values + base + stride, vl);

                vbool32_t mswap = __riscv_vmslt_vv_i32m1_b32(vleft, vright, vl);
                if (__riscv_vcpop_m_b32(mswap, vl) != 0) {
                    swapped = 1;
                }

                vint32m1_t vmaxv = __riscv_vmax_vv_i32m1(vleft, vright, vl);
                vint32m1_t vminv = __riscv_vmin_vv_i32m1(vleft, vright, vl);

                vint32m1_t vleft_minus = __riscv_vsub_vx_i32m1(vmaxv, limit, vl);
                vint32m1_t vright_adj = __riscv_vmax_vv_i32m1(vminv, vleft_minus, vl);

                __riscv_vse32_v_i32m1(values + base, vmaxv, vl);
                __riscv_vse32_v_i32m1(values + base + stride, vright_adj, vl);
                base += (int)vl;
            }

            if (!swapped) {
                break;
            }
        }
    }

    long long sum = 0;
    {
        const size_t vlmax_e32 = __riscv_vsetvlmax_e32m1();
        vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax_e32);
        int count = (n + stride - 1) / stride;
        ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

        for (int i = 0; i < count;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(count - i));
            vint32m1_t vs = __riscv_vlse32_v_i32m1(values + (ptrdiff_t)i * (ptrdiff_t)stride, byte_stride, vl);
            vacc = __riscv_vadd_vv_i64m2(vacc, __riscv_vsext_vf2_i64m2(vs, vl), vl);
            i += (int)vl;
        }

        vint64m1_t red = __riscv_vredsum_vs_i64m2_i64m1(vacc, __riscv_vmv_v_x_i64m1(0, 1), vlmax_e32);
        sum = (long long)__riscv_vmv_x_s_i64m1_i64(red);
        sum -= (long long)count * (long long)limit;
    }

    return (int)sum;
}
