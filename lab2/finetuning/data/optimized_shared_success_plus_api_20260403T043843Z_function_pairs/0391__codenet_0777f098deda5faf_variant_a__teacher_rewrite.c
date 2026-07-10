/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0391
 * Dataset record id: teacher::codenet_0777f098deda5faf_variant_a::grounded_direct_v1
 * sample_id: codenet_0777f098deda5faf_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
unsigned long long stride_conditional_gcd_reduce(const unsigned int *arr, int len, int stride, unsigned int threshold, unsigned int *gcd_out) {
    int idx = 0;
    unsigned int g = 0U;
    unsigned long long sum = 0ULL;

    if (gcd_out == 0) {
        return 0ULL;
    }
    *gcd_out = 0U;

    if (arr == 0 || len <= 0 || stride <= 0) {
        return 0ULL;
    }

    while (idx < len) {
        unsigned int v = *(arr + idx);

        if (v != 0U) {
            if (g == 0U) {
                g = v;
            } else {
                unsigned int a = g;
                unsigned int b = v;
                while (b != 0U) {
                    unsigned int temp = b;
                    b = a % b;
                    a = temp;
                }
                g = a;
            }

            if (v >= threshold) {
                if (g != 0U && (v % g) == 0U) {
                    sum += (unsigned long long)v;
                } else {
                    sum += (unsigned long long)(v - threshold + 1U);
                }
            }
        } else if (threshold == 0U) {
            sum += 1ULL;
        }

        idx += stride;
    }

    *gcd_out = g;
    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
unsigned long long stride_conditional_gcd_reduce(const unsigned int *arr, int len, int stride, unsigned int threshold, unsigned int *gcd_out)
{
    if (gcd_out == 0) {
        return 0ULL;
    }
    *gcd_out = 0U;

    if (arr == 0 || len <= 0 || stride <= 0) {
        return 0ULL;
    }

    unsigned int g = 0U;
    unsigned long long sum = 0ULL;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(unsigned int);

    int idx = 0;
    if (threshold == 0U) {
        while (idx < len) {
            int rem_len = len - idx;
            size_t remaining = (size_t)((rem_len + stride - 1) / stride);
            size_t vl = __riscv_vsetvl_e32m1(remaining);

            const unsigned int *base = arr + idx;
            vuint32m1_t vv = __riscv_vlse32_v_u32m1(base, byte_stride, vl);

            vbool32_t mzero = __riscv_vmseq_vx_u32m1_b32(vv, 0U, vl);
            vuint32m1_t vone = __riscv_vmv_v_x_u32m1(1U, vl);
            vuint32m1_t vcontrib = __riscv_vmerge_vvm_u32m1(vv, vone, mzero, vl);

            vuint64m1_t vinit64 = __riscv_vmv_v_x_u64m1(0ULL, vl);
            vuint64m1_t vred64 = __riscv_vwredsumu_vs_u32m1_u64m1(vcontrib, vinit64, vl);
            sum += (unsigned long long)__riscv_vmv_x_s_u64m1_u64(vred64);

            if (g != 1U) {
                for (size_t j = 0; j < vl; ++j) {
                    unsigned int v = base[j * (size_t)stride];
                    if (v != 0U) {
                        if (g == 0U) {
                            g = v;
                        } else if (g != 1U) {
                            unsigned int a = g;
                            unsigned int b = v;
                            while (b != 0U) {
                                unsigned int temp = b;
                                b = a % b;
                                a = temp;
                            }
                            g = a;
                        }
                    }
                }
            }

            idx += stride * (int)vl;
        }
    } else {
        while (idx < len) {
            int rem_len = len - idx;
            size_t remaining = (size_t)((rem_len + stride - 1) / stride);
            size_t vl = __riscv_vsetvl_e32m1(remaining);

            const unsigned int *base = arr + idx;
            vuint32m1_t vv = __riscv_vlse32_v_u32m1(base, byte_stride, vl);

            vbool32_t mge = __riscv_vmsgeu_vx_u32m1_b32(vv, threshold, vl);
            vbool32_t mnz = __riscv_vmsne_vx_u32m1_b32(vv, 0U, vl);
            vbool32_t madd = __riscv_vmand_mm_b32(mge, mnz, vl);

            vuint32m1_t vzero = __riscv_vmv_v_x_u32m1(0U, vl);
            vuint32m1_t vcontrib = __riscv_vmerge_vvm_u32m1(vzero, vv, madd, vl);

            vuint64m1_t vinit64 = __riscv_vmv_v_x_u64m1(0ULL, vl);
            vuint64m1_t vred64 = __riscv_vwredsumu_vs_u32m1_u64m1(vcontrib, vinit64, vl);
            sum += (unsigned long long)__riscv_vmv_x_s_u64m1_u64(vred64);

            if (g != 1U) {
                for (size_t j = 0; j < vl; ++j) {
                    unsigned int v = base[j * (size_t)stride];
                    if (v != 0U) {
                        if (g == 0U) {
                            g = v;
                        } else if (g != 1U) {
                            unsigned int a = g;
                            unsigned int b = v;
                            while (b != 0U) {
                                unsigned int temp = b;
                                b = a % b;
                                a = temp;
                            }
                            g = a;
                        }
                    }
                }
            }

            idx += stride * (int)vl;
        }
    }

    *gcd_out = g;
    return sum;
}
