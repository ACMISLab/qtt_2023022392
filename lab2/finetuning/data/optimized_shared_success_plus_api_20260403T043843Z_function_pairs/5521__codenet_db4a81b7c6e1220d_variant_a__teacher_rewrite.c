/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5521
 * Dataset record id: teacher::codenet_db4a81b7c6e1220d_variant_a::grounded_direct_v1
 * sample_id: codenet_db4a81b7c6e1220d_variant_a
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
int enforce_backward_ceiling(int *arr, int length, int stride, int slack, unsigned char *updated) {
    if (arr == 0 || length <= 0 || stride <= 0) {
        return 0;
    }

    int running_max = arr[(length - 1) * stride];
    int changed = 0;

    if (updated != 0) {
        updated[length - 1] = 0;
    }

    for (int i = length - 2; i >= 0; --i) {
        int idx = i * stride;
        int v = arr[idx];

        if (v > running_max) {
            running_max = v;
            if (updated != 0) {
                updated[i] = 0;
            }
            continue;
        }

        int min_allowed = running_max - slack;
        if (v < min_allowed) {
            arr[idx] = min_allowed;
            changed++;
            if (updated != 0) {
                updated[i] = 1;
            }
        } else if (updated != 0) {
            updated[i] = 0;
        }
    }

    return changed;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int enforce_backward_ceiling(int *arr, int length, int stride, int slack, unsigned char *updated)
{
    if (arr == 0 || length <= 0 || stride <= 0) {
        return 0;
    }

    int running_max = arr[(length - 1) * stride];
    if (updated != 0) {
        updated[length - 1] = 0;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)length);
    vint32m1_t vcount = __riscv_vmv_v_x_i32m1(0, vlmax);
    vuint32m1_t vid_max = __riscv_vid_v_u32m1(vlmax);

    int i = length - 2;
    while (i >= 0) {
        size_t rem = (size_t)(i + 1);
        size_t vl = rem >= vlmax ? vlmax : rem;
        int block_start = i - (int)vl + 1;

        vint32m1_t vin = __riscv_vlse32_v_i32m1(arr + block_start * stride, byte_stride, vl);

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vint32m1_t vsuf = vin;
        for (size_t offset = 1; offset < vl; offset <<= 1) {
            vint32m1_t shifted = __riscv_vslidedown_vx_i32m1(vsuf, offset, vl);
            vbool32_t m_valid =
                __riscv_vmsltu_vx_u32m1_b32(vid, (unsigned)(vl - offset), vl);
            vint32m1_t vmax = __riscv_vmax_vv_i32m1(vsuf, shifted, vl);
            vsuf = __riscv_vmerge_vvm_i32m1(vsuf, vmax, m_valid, vl);
        }

        vint32m1_t vright = __riscv_vslide1down_vx_i32m1(vsuf, running_max, vl);
        vright = __riscv_vmax_vx_i32m1(vright, running_max, vl);

        vbool32_t m_newmax = __riscv_vmsgt_vv_i32m1_b32(vin, vright, vl);
        vint32m1_t vmin = __riscv_vsub_vx_i32m1(vright, slack, vl);
        vint32m1_t vclamped = __riscv_vmax_vv_i32m1(vin, vmin, vl);
        vint32m1_t vout = __riscv_vmerge_vvm_i32m1(vclamped, vin, m_newmax, vl);
        __riscv_vsse32_v_i32m1(arr + block_start * stride, byte_stride, vout, vl);

        vbool32_t m_lt = __riscv_vmslt_vv_i32m1_b32(vin, vmin, vl);
        vbool32_t m_changed = __riscv_vmandn_mm_b32(m_lt, m_newmax, vl);

        if (updated != 0) {
            vuint8mf4_t vzero8 = __riscv_vmv_v_x_u8mf4(0, vl);
            vuint8mf4_t vone8 = __riscv_vmv_v_x_u8mf4(1, vl);
            vuint8mf4_t vupd = __riscv_vmerge_vvm_u8mf4(vzero8, vone8, m_changed, vl);
            __riscv_vse8_v_u8mf4(updated + block_start, vupd, vl);
        }

        vbool32_t m_count = m_changed;
        if (vl < vlmax) {
            vbool32_t m_inrange = __riscv_vmsltu_vx_u32m1_b32(vid_max, (unsigned)vl, vlmax);
            m_count = __riscv_vmand_mm_b32(m_changed, m_inrange, vlmax);
        }
        vint32m1_t vadd = __riscv_vmv_v_x_i32m1(0, vlmax);
        vadd = __riscv_vmerge_vxm_i32m1(vadd, 1, m_count, vlmax);
        vcount = __riscv_vadd_vv_i32m1(vcount, vadd, vlmax);

        int block_max = 0;
        __riscv_vse32_v_i32m1(&block_max, vsuf, 1);
        if (block_max > running_max) {
            running_max = block_max;
        }

        i = block_start - 1;
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vcount, vzero, vlmax);
    int changed = 0;
    __riscv_vse32_v_i32m1(&changed, vred, 1);
    return changed;
}
