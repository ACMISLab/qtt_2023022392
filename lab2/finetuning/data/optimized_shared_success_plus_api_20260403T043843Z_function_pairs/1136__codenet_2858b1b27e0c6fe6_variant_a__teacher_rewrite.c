/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1136
 * Dataset record id: teacher::codenet_2858b1b27e0c6fe6_variant_a::grounded_direct_v1
 * sample_id: codenet_2858b1b27e0c6fe6_variant_a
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
unsigned long long reverse_stride_product(const unsigned int *arr, int n, int stride, unsigned int min_term)
{
    if (arr == 0 || n <= 0 || stride <= 0) {
        return 0ULL;
    }

    unsigned long long acc = 1ULL;
    int pos = (n - 1) * stride;

    while (n-- > 0) {
        unsigned int term = arr[pos];
        if (term < min_term) {
            term = min_term;
        } else if ((term & 1U) == 0U) {
            term = term - (term >> 2);
        }

        acc *= (unsigned long long)term;
        pos -= stride;
    }

    return acc;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
unsigned long long reverse_stride_product(const unsigned int *arr, int n, int stride, unsigned int min_term)
{
    if (arr == 0 || n <= 0 || stride <= 0) {
        return 0ULL;
    }

    int remaining = n;
    int pos = (n - 1) * stride;
    ptrdiff_t byte_stride = -((ptrdiff_t)stride * (ptrdiff_t)sizeof(unsigned int));

    size_t vlmax = __riscv_vsetvl_e64m2((size_t)remaining);
    vuint64m2_t vacc = __riscv_vmv_v_x_u64m2(1ULL, vlmax);

    while (remaining > 0) {
        __riscv_vsetvl_e32m1(vlmax);
        int chunk = remaining < (int)vlmax ? remaining : (int)vlmax;
        vuint32m1_t vidx = __riscv_vid_v_u32m1(vlmax);
        vbool32_t mask = __riscv_vmsltu_vx_u32m1_b32(vidx, (unsigned int)chunk, vlmax);

        vuint32m1_t vterm = __riscv_vmv_v_x_u32m1(0U, vlmax);
        vterm = __riscv_vlse32_v_u32m1_m(mask, (const uint32_t *)(arr + pos), byte_stride, vlmax);

        vbool32_t mask_ge = __riscv_vmsgeu_vx_u32m1_b32(vterm, min_term, vlmax);
        vterm = __riscv_vmaxu_vx_u32m1(vterm, min_term, vlmax);

        vuint32m1_t vlow = __riscv_vand_vx_u32m1(vterm, 1U, vlmax);
        vbool32_t mask_even = __riscv_vmseq_vx_u32m1_b32(vlow, 0U, vlmax);
        vbool32_t mask_adj = __riscv_vmand_mm_b32(mask_even, mask_ge, vlmax);

        vuint32m1_t vsh = __riscv_vsrl_vx_u32m1(vterm, 2, vlmax);
        vterm = __riscv_vsub_vv_u32m1_m(mask_adj, vterm, vsh, vlmax);

        vuint64m2_t vterm64 = __riscv_vwcvtu_x_x_v_u64m2(vterm, vlmax);

        __riscv_vsetvl_e64m2(vlmax);
        vacc = __riscv_vmul_vv_u64m2_m(mask, vacc, vterm64, vlmax);

        remaining -= chunk;
        pos -= chunk * stride;
    }

    __riscv_vsetvl_e64m2(vlmax);
    unsigned long long acc = 1ULL;
    uint64_t lane_buf[vlmax];
    __riscv_vse64_v_u64m2(lane_buf, vacc, vlmax);
    for (size_t i = 0; i < vlmax; ++i) {
        acc *= (unsigned long long)lane_buf[i];
    }
    return acc;
}
