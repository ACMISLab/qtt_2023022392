/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1548
 * Dataset record id: teacher::codenet_3760caa9db9c08d1_variant_a::grounded_direct_v1
 * sample_id: codenet_3760caa9db9c08d1_variant_a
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
int sieve_like_stride_reduce(const int *input, int n, int *mask, int stride)
{
    if (!input || !mask || n <= 0 || stride <= 0) {
        return 0;
    }

    for (int i = 0; i < n; ++i) {
        mask[i] = 1;
    }

    for (int i = stride; i < n; i += stride) {
        int pivot = input[i];
        if (mask[i] && pivot > 1) {
            for (int j = i + stride; j < n; j += stride) {
                if (mask[j] && input[j] % pivot == 0) {
                    mask[j] = 0;
                }
            }
        }
    }

    int total = 0;
    for (int i = 0; i < n; ++i) {
        if (mask[i]) {
            total += input[i];
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int sieve_like_stride_reduce(const int *input, int n, int *mask, int stride)
{
#include <stddef.h>
#include <stdint.h>
#include <riscv_vector.h>
    if (!input || !mask || n <= 0 || stride <= 0) {
        return 0;
    }

    {
        int i = 0;
        int32_t *m32 = (int32_t *)mask;
        while (i < n) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
            vint32m1_t ones = __riscv_vmv_v_x_i32m1(1, vl);
            __riscv_vse32_v_i32m1(m32 + i, ones, vl);
            i += (int)vl;
        }
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int32_t);

    for (int i = stride; i < n; i += stride) {
        int pivot = input[i];
        if (mask[i] && pivot > 1) {
            int j0 = i + stride;
            if (j0 >= n) {
                continue;
            }

            int count = (n - j0 + stride - 1) / stride;
            int k = 0;

            const int32_t *in_base = (const int32_t *)input + j0;
            int32_t *m_base = (int32_t *)mask + j0;

            while (k < count) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(count - k));

                const int32_t *in_ptr = in_base + (ptrdiff_t)k * (ptrdiff_t)stride;
                int32_t *m_ptr = m_base + (ptrdiff_t)k * (ptrdiff_t)stride;

                vint32m1_t vin = __riscv_vlse32_v_i32m1(in_ptr, byte_stride, vl);
                vint32m1_t q = __riscv_vdiv_vx_i32m1(vin, (int32_t)pivot, vl);
                vint32m1_t prod = __riscv_vmul_vx_i32m1(q, (int32_t)pivot, vl);
                vint32m1_t rem = __riscv_vsub_vv_i32m1(vin, prod, vl);
                vbool32_t div0 = __riscv_vmseq_vx_i32m1_b32(rem, 0, vl);

                vint32m1_t zeros = __riscv_vmv_v_x_i32m1(0, vl);
                __riscv_vsse32_v_i32m1_m(div0, m_ptr, byte_stride, zeros, vl);

                k += (int)vl;
            }
        }
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    {
        int i = 0;
        const int32_t *in32 = (const int32_t *)input;
        const int32_t *m32 = (const int32_t *)mask;
        while (i < n) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
            vint32m1_t vin = __riscv_vle32_v_i32m1(in32 + i, vl);
            vint32m1_t vm = __riscv_vle32_v_i32m1(m32 + i, vl);
            vint32m1_t vsel = __riscv_vmul_vv_i32m1(vin, vm, vl);
            vacc = __riscv_vadd_vv_i32m1_tu(vacc, vacc, vsel, vl);
            i += (int)vl;
        }
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vsum);
}
