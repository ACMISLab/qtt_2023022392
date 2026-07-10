/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2022
 * Dataset record id: teacher::codenet_492a6e4cfb2f2f81_variant_a::grounded_direct_v1
 * sample_id: codenet_492a6e4cfb2f2f81_variant_a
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
int count_strided_triplet_residuals(const int *arr, int n, int stride, int target, int *residual_bins, int bin_count) {
    if (arr == 0 || residual_bins == 0 || n <= 0 || stride <= 0 || bin_count <= 0) {
        return 0;
    }

    for (int b = 0; b < bin_count; ++b) {
        residual_bins[b] = 0;
    }

    int hit_count = 0;
    for (int i = 0; i < n; i += stride) {
        int ai = *(arr + i);
        for (int j = i + stride; j < n; j += stride) {
            int aj = *(arr + j);
            for (int k = j + stride; k < n; k += stride) {
                int rem = target - ai - aj - *(arr + k);
                if (rem >= 0 && rem < bin_count) {
                    residual_bins[rem] += 1;
                    hit_count++;
                }
            }
        }
    }

    return hit_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_strided_triplet_residuals(const int *arr,
                                   int n,
                                   int stride,
                                   int target,
                                   int *residual_bins,
                                   int bin_count)
{
    if (arr == 0 || residual_bins == 0 || n <= 0 || stride <= 0 || bin_count <= 0) {
        return 0;
    }

    for (int b = 0; b < bin_count; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(bin_count - b));
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(residual_bins + b, vzero, vl);
        b += (int)vl;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vuint32m1_t vhit_acc = __riscv_vmv_v_x_u32m1(0, vlmax);

    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    for (int i = 0; i < n; i += stride) {
        int ai = *(arr + i);
        for (int j = i + stride; j < n; j += stride) {
            int aj = *(arr + j);
            int partial = target - ai - aj;

            int k = j + stride;
            while (k < n) {
                int remaining = (n - k + stride - 1) / stride;
                size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);

                vint32m1_t vk = __riscv_vlse32_v_i32m1(arr + k, byte_stride, vl);
                vint32m1_t vrem = __riscv_vrsub_vx_i32m1(vk, partial, vl);

                vbool32_t m_ge0 = __riscv_vmsge_vx_i32m1_b32(vrem, 0, vl);
                vbool32_t m_lt = __riscv_vmslt_vx_i32m1_b32(vrem, bin_count, vl);
                vbool32_t m_valid = __riscv_vmand_mm_b32(m_ge0, m_lt, vl);

                vuint32m1_t vzero_u32 = __riscv_vmv_v_x_u32m1(0, vl);
                vuint32m1_t vones = __riscv_vmerge_vxm_u32m1(vzero_u32, 1u, m_valid, vl);
                vhit_acc = __riscv_vadd_vv_u32m1(vhit_acc, vones, vl);

                vbool32_t pending = m_valid;
                while (__riscv_vcpop_m_b32(pending, vl) != 0) {
                    long first = __riscv_vfirst_m_b32(pending, vl);
                    vint32m1_t vfirstval = __riscv_vslidedown_vx_i32m1(vrem, (size_t)first, vl);
                    int rem0 = __riscv_vmv_x_s_i32m1_i32(vfirstval);

                    vbool32_t m_eq = __riscv_vmseq_vx_i32m1_b32(vrem, rem0, vl);
                    vbool32_t m_take = __riscv_vmand_mm_b32(pending, m_eq, vl);
                    size_t cnt = __riscv_vcpop_m_b32(m_take, vl);
                    residual_bins[rem0] += (int)cnt;

                    pending = __riscv_vmand_mm_b32(pending, __riscv_vmnot_m_b32(m_take, vl), vl);
                }

                k += (int)vl * stride;
            }
        }
    }

    __riscv_vsetvl_e32m1(vlmax);
    vuint32m1_t vinit = __riscv_vmv_v_x_u32m1(0, vlmax);
    vuint32m1_t vred = __riscv_vredsum_vs_u32m1_u32m1(vhit_acc, vinit, vlmax);
    return (int)__riscv_vmv_x_s_u32m1_u32(vred);
}
