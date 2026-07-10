/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6614
 * Dataset record id: teacher::codenet_02793b0052308bea_variant_a::grounded_direct_v1
 * sample_id: codenet_02793b0052308bea_variant_a
 * split: val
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
int sanitize_strided_array(int *data, int count, int stride, const int *ban_list, int ban_count, int replacement, int *sum_out) {
    int replaced = 0;
    int sum = 0;

    if (stride <= 0) {
        if (sum_out) {
            *sum_out = 0;
        }
        return 0;
    }

    for (int i = 0; i < count; ++i) {
        int *slot = data + i * stride;
        int value = *slot;
        int banned = 0;

        for (int j = 0; j < ban_count; ++j) {
            if (value == ban_list[j]) {
                banned = 1;
                break;
            }
        }

        if (banned) {
            *slot = replacement;
            replaced++;
        } else if (value < replacement) {
            *slot = value + (replacement - value) / 2;
        }

        sum += *slot;
    }

    if (sum_out) {
        *sum_out = sum;
    }

    return replaced;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int sanitize_strided_array(int *data, int count, int stride, const int *ban_list, int ban_count, int replacement, int *sum_out)
{
    int replaced = 0;
    int sum = 0;

    if (stride <= 0) {
        if (sum_out) {
            *sum_out = 0;
        }
        return 0;
    }

    if (count <= 0) {
        if (sum_out) {
            *sum_out = 0;
        }
        return 0;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
    vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vsum = vzero;

    for (int i = 0; i < count; i += (int)vlmax) {
        size_t remaining = (size_t)(count - i);
        vbool32_t active = __riscv_vmsltu_vx_u32m1_b32(vid, remaining, vlmax);

        const int32_t *base = (const int32_t *)(data + (ptrdiff_t)i * (ptrdiff_t)stride);
        vint32m1_t vs = __riscv_vlse32_v_i32m1_m(active, base, byte_stride, vlmax);

        vbool32_t banned = __riscv_vmsltu_vx_u32m1_b32(vid, 0, vlmax);
        if (ban_count > 0) {
            banned = __riscv_vmseq_vx_i32m1_b32(vs, ban_list[0], vlmax);
            for (int j = 1; j < ban_count; ++j) {
                vbool32_t m = __riscv_vmseq_vx_i32m1_b32(vs, ban_list[j], vlmax);
                banned = __riscv_vmor_mm_b32(banned, m, vlmax);
            }
            banned = __riscv_vmand_mm_b32(banned, active, vlmax);
        }

        if (ban_count > 0) {
            replaced += (int)__riscv_vcpop_m_b32(banned, vlmax);
        }

        vbool32_t less = __riscv_vmslt_vx_i32m1_b32(vs, replacement, vlmax);
        less = __riscv_vmand_mm_b32(less, active, vlmax);
        less = __riscv_vmandn_mm_b32(less, banned, vlmax);

        vint32m1_t diff = __riscv_vrsub_vx_i32m1(vs, replacement, vlmax);
        vint32m1_t half = __riscv_vsra_vx_i32m1(diff, 1, vlmax);
        vint32m1_t adj = __riscv_vadd_vv_i32m1(vs, half, vlmax);

        vint32m1_t vout = __riscv_vmerge_vvm_i32m1(vs, adj, less, vlmax);
        vint32m1_t vrep = __riscv_vmv_v_x_i32m1(replacement, vlmax);
        vout = __riscv_vmerge_vvm_i32m1(vout, vrep, banned, vlmax);

        __riscv_vsse32_v_i32m1_m(active, (int32_t *)base, byte_stride, vout, vlmax);

        vint32m1_t vaddend = __riscv_vmerge_vvm_i32m1(vzero, vout, active, vlmax);
        vsum = __riscv_vadd_vv_i32m1(vsum, vaddend, vlmax);
    }

    vint32m1_t vres = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vlmax);
    sum = __riscv_vmv_x_s_i32m1_i32(vres);

    if (sum_out) {
        *sum_out = sum;
    }

    return replaced;
}
