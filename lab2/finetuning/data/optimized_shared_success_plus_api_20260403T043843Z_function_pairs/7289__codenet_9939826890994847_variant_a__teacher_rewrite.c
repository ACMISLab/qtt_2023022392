/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7289
 * Dataset record id: teacher::codenet_9939826890994847_variant_a::grounded_direct_v1
 * sample_id: codenet_9939826890994847_variant_a
 * split: test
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
int lower_copy_stride_reduce(const char *src, int len, int stride, char *dst, int dst_cap, int *changed_count) {
    if (!src || !dst || len < 0 || dst_cap <= 0 || stride <= 0) {
        if (changed_count) {
            *changed_count = 0;
        }
        return 0;
    }

    int out = 0;
    int changed = 0;
    int checksum = 0;

    for (int i = 0; i < len && out < dst_cap - 1; i += stride) {
        unsigned char c = (unsigned char)src[i];
        if (c == '\0') {
            break;
        }
        if (c >= 'A' && c <= 'Z') {
            c = (unsigned char)(c + ('a' - 'A'));
            changed++;
        } else if (c >= '0' && c <= '9') {
            c = (unsigned char)'_';
        }
        dst[out] = (char)c;
        checksum += (int)c;
        out++;
    }

    dst[out] = '\0';
    if (changed_count) {
        *changed_count = changed;
    }
    return checksum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int lower_copy_stride_reduce(const char *src, int len, int stride, char *dst, int dst_cap, int *changed_count)
{
    if (!src || !dst || len < 0 || dst_cap <= 0 || stride <= 0) {
        if (changed_count) {
            *changed_count = 0;
        }
        return 0;
    }

    int out = 0;
    int changed_scalar = 0;
    int checksum_scalar = 0;
    int i = 0;
    ptrdiff_t byte_stride = (ptrdiff_t)stride;

    size_t vlmax = __riscv_vsetvl_e8mf4((size_t)-1);
    int vlmax_i = (int)vlmax;
    if (vlmax_i > 0) {
        vuint32m1_t vsum = __riscv_vmv_v_x_u32m1(0, vlmax);
        vuint32m1_t vchg = __riscv_vmv_v_x_u32m1(0, vlmax);
        vuint32m1_t vzero32 = __riscv_vmv_v_x_u32m1(0, vlmax);

        while (i < len && out + vlmax_i <= dst_cap - 1) {
            int remaining_steps = (len - i + stride - 1) / stride;
            if (remaining_steps < vlmax_i) {
                break;
            }

            size_t vl = vlmax;
            vuint8mf4_t vin = __riscv_vlse8_v_u8mf4((const uint8_t *)(src + i), byte_stride, vl);
            vbool32_t mz = __riscv_vmseq_vx_u8mf4_b32(vin, 0, vl);
            long first_z = __riscv_vfirst_m_b32(mz, vl);
            if (first_z >= 0) {
                break;
            }

            vbool32_t mgeA = __riscv_vmsgeu_vx_u8mf4_b32(vin, (uint8_t)'A', vl);
            vbool32_t mltZ1 = __riscv_vmsltu_vx_u8mf4_b32(vin, (uint8_t)('Z' + 1), vl);
            vbool32_t mupper = __riscv_vmand_mm_b32(mgeA, mltZ1, vl);

            vbool32_t mge0 = __riscv_vmsgeu_vx_u8mf4_b32(vin, (uint8_t)'0', vl);
            vbool32_t mlt9_1 = __riscv_vmsltu_vx_u8mf4_b32(vin, (uint8_t)('9' + 1), vl);
            vbool32_t mdigit = __riscv_vmand_mm_b32(mge0, mlt9_1, vl);

            vuint8mf4_t vlow = __riscv_vadd_vx_u8mf4(vin, (uint8_t)('a' - 'A'), vl);
            vuint8mf4_t vout = __riscv_vmerge_vvm_u8mf4(vin, vlow, mupper, vl);
            vout = __riscv_vmerge_vxm_u8mf4(vout, (uint8_t)'_', mdigit, vl);

            __riscv_vse8_v_u8mf4((uint8_t *)(dst + out), vout, vl);

            vuint32m1_t vout32 = __riscv_vzext_vf4_u32m1(vout, vl);
            vsum = __riscv_vadd_vv_u32m1(vsum, vout32, vl);

            vuint32m1_t vinc = __riscv_vmerge_vxm_u32m1(vzero32, 1u, mupper, vl);
            vchg = __riscv_vadd_vv_u32m1(vchg, vinc, vl);

            i += vlmax_i * stride;
            out += vlmax_i;
        }

        vuint32m1_t sum_red = __riscv_vredsum_vs_u32m1_u32m1(vsum, vzero32, vlmax);
        vuint32m1_t chg_red = __riscv_vredsum_vs_u32m1_u32m1(vchg, vzero32, vlmax);
        checksum_scalar += (int)__riscv_vmv_x_s_u32m1_u32(sum_red);
        changed_scalar += (int)__riscv_vmv_x_s_u32m1_u32(chg_red);
    }

    for (; i < len && out < dst_cap - 1; i += stride) {
        unsigned char c = (unsigned char)src[i];
        if (c == '\0') {
            break;
        }
        if (c >= (unsigned char)'A' && c <= (unsigned char)'Z') {
            c = (unsigned char)(c + ((unsigned char)'a' - (unsigned char)'A'));
            changed_scalar++;
        } else if (c >= (unsigned char)'0' && c <= (unsigned char)'9') {
            c = (unsigned char)'_';
        }
        dst[out] = (char)c;
        checksum_scalar += (int)c;
        out++;
    }

    dst[out] = '\0';
    if (changed_count) {
        *changed_count = changed_scalar;
    }
    return checksum_scalar;
}
