/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6008
 * Dataset record id: teacher::codenet_27390b7edfebc099_variant_a::whitelist_strict_v1
 * sample_id: codenet_27390b7edfebc099_variant_a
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
int prime_stride_filter_sum(const int *src, int len, int stride, unsigned char *flags, int *reduced_sum) {
    if (src == 0 || flags == 0 || reduced_sum == 0 || len <= 0) {
        return 0;
    }

    for (int i = 0; i < len; ++i) {
        *(flags + i) = 1u;
    }
    flags[0] = 0u;
    if (len > 1) {
        flags[1] = 0u;
    }

    for (int p = 2; p * p < len; ++p) {
        if (flags[p]) {
            for (int j = p * p; j < len; j += p) {
                flags[j] = 0u;
            }
        }
    }

    if (stride < 1) {
        stride = 1;
    }

    int sum = 0;
    int kept = 0;
    for (int i = 0; i < len; i += stride) {
        if (flags[i]) {
            if (src[i] > 0) {
                sum += src[i];
                ++kept;
            }
        } else if (src[i] < 0) {
            sum -= src[i];
        }
    }

    *reduced_sum = sum;
    return kept;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int prime_stride_filter_sum(const int *src, int len, int stride, unsigned char *flags, int *reduced_sum)
{
    if (src == 0 || flags == 0 || reduced_sum == 0 || len <= 0) {
        return 0;
    }

    for (int i = 0; i < len; ++i) {
        flags[i] = 1u;
    }
    flags[0] = 0u;
    if (len > 1) {
        flags[1] = 0u;
    }

    for (int p = 2; p * p < len; ++p) {
        if (flags[p]) {
            for (int j = p * p; j < len; j += p) {
                flags[j] = 0u;
            }
        }
    }

    if (stride < 1) {
        stride = 1;
    }

    int count = (len - 1) / stride + 1;
    ptrdiff_t byte_stride_i32 = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    ptrdiff_t byte_stride_u8 = (ptrdiff_t)stride;

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vint32m1_t vsum_acc = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vkept_acc = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int k = 0; k < count; ) {
        const size_t vl = __riscv_vsetvl_e32m1((size_t)(count - k));

        const int idx0 = k * stride;
        const vint32m1_t vsrc = __riscv_vlse32_v_i32m1((const int32_t *)(src + idx0), byte_stride_i32, vl);

        const size_t vl8 = __riscv_vsetvl_e8mf4(vl);
        const vuint8mf4_t vflag8 = __riscv_vlse8_v_u8mf4((const uint8_t *)(flags + idx0), byte_stride_u8, vl8);
        const size_t vl32 = __riscv_vsetvl_e32m1(vl8);
        const vuint32m1_t vflag32 = __riscv_vzext_vf4_u32m1(vflag8, vl32);
        const vbool32_t m_flag = __riscv_vmsne_vx_u32m1_b32(vflag32, 0, vl32);

        const vbool32_t m_pos = __riscv_vmsgt_vx_i32m1_b32(vsrc, 0, vl);
        const vbool32_t m_neg = __riscv_vmslt_vx_i32m1_b32(vsrc, 0, vl);

        const vbool32_t m_kept = __riscv_vmand_mm_b32(m_flag, m_pos, vl);
        const vbool32_t m_sub = __riscv_vmand_mm_b32(__riscv_vmnot_m_b32(m_flag, vl), m_neg, vl);

        vint32m1_t vcontrib = __riscv_vmv_v_x_i32m1(0, vl);
        vcontrib = __riscv_vmerge_vvm_i32m1(vcontrib, vsrc, m_kept, vl);

        const vint32m1_t vneg = __riscv_vmul_vx_i32m1(vsrc, (int32_t)-1, vl);
        vcontrib = __riscv_vmerge_vvm_i32m1(vcontrib, vneg, m_sub, vl);

        vsum_acc = __riscv_vadd_vv_i32m1(vsum_acc, vcontrib, vl);

        vint32m1_t vkept = __riscv_vmv_v_x_i32m1(0, vl);
        vkept = __riscv_vmerge_vxm_i32m1(vkept, 1, m_kept, vl);
        vkept_acc = __riscv_vadd_vv_i32m1(vkept_acc, vkept, vl);

        k += (int)vl;
    }

    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    const vint32m1_t vsum_red = __riscv_vredsum_vs_i32m1_i32m1(vsum_acc, vzero, vlmax);
    const vint32m1_t vkept_red = __riscv_vredsum_vs_i32m1_i32m1(vkept_acc, vzero, vlmax);
    const int sum = (int)__riscv_vmv_x_s_i32m1_i32(vsum_red);
    const int kept = (int)__riscv_vmv_x_s_i32m1_i32(vkept_red);

    *reduced_sum = sum;
    return kept;
}
