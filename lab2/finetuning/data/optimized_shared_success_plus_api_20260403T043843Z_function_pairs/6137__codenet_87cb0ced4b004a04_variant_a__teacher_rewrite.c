/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6137
 * Dataset record id: teacher::codenet_87cb0ced4b004a04_variant_a::whitelist_strict_v1
 * sample_id: codenet_87cb0ced4b004a04_variant_a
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
int lowercase_stride_reduce(char *text, int length, int stride, int *changed_count) {
    int changed = 0;
    int checksum = 0;

    if (stride <= 0) {
        stride = 1;
    }

    for (int i = 0; i < length; i += stride) {
        unsigned char c = (unsigned char)text[i];
        if (c >= 'A' && c <= 'Z') {
            c = (unsigned char)(c + ('a' - 'A'));
            text[i] = (char)c;
            changed++;
        }
        checksum += (int)c;
    }

    if (changed_count != 0) {
        *changed_count = changed;
    }

    return checksum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int lowercase_stride_reduce(char *text, int length, int stride, int *changed_count)
{
    if (stride <= 0) {
        stride = 1;
    }

    int changed = 0;
    int checksum = 0;

    if (length > 0) {
        int count = 1 + (length - 1) / stride;
        ptrdiff_t byte_stride = (ptrdiff_t)stride;

        size_t vlmax = __riscv_vsetvl_e32m4((size_t)count);
        vuint32m4_t vsum = __riscv_vmv_v_x_u32m4(0, vlmax);
        vuint32m4_t vchg = __riscv_vmv_v_x_u32m4(0, vlmax);

        for (int k = 0; k < count;) {
            size_t vl = __riscv_vsetvl_e8m1((size_t)(count - k));
            uint8_t *base = (uint8_t *)text + (ptrdiff_t)k * byte_stride;
            vuint8m1_t vc = __riscv_vlse8_v_u8m1((const uint8_t *)base, byte_stride, vl);

            vbool8_t m_geA = __riscv_vmsgeu_vx_u8m1_b8(vc, (uint8_t)'A', vl);
            vbool8_t m_leZ = __riscv_vmsleu_vx_u8m1_b8(vc, (uint8_t)'Z', vl);
            vbool8_t m_upper = __riscv_vmand_mm_b8(m_geA, m_leZ, vl);

            vc = __riscv_vadd_vx_u8m1_m(m_upper, vc, (uint8_t)('a' - 'A'), vl);
            __riscv_vsse8_v_u8m1(base, byte_stride, vc, vl);

            vl = __riscv_vsetvl_e32m4(vl);
            vuint32m4_t vc32 = __riscv_vzext_vf4_u32m4(vc, vl);
            vsum = __riscv_vadd_vv_u32m4(vsum, vc32, vl);
            vchg = __riscv_vadd_vx_u32m4_m(m_upper, vchg, 1u, vl);

            k += (int)vl;
        }

        vlmax = __riscv_vsetvl_e32m4(vlmax);
        uint32_t sum_lanes[vlmax];
        uint32_t chg_lanes[vlmax];
        __riscv_vse32_v_u32m4(sum_lanes, vsum, vlmax);
        __riscv_vse32_v_u32m4(chg_lanes, vchg, vlmax);
        for (size_t lane = 0; lane < vlmax; ++lane) {
            checksum += (int)sum_lanes[lane];
            changed += (int)chg_lanes[lane];
        }
    }

    if (changed_count != 0) {
        *changed_count = changed;
    }

    return checksum;
}
