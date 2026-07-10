/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4476
 * Dataset record id: teacher::codenet_acbbcb8481aa2dbc_variant_a::grounded_direct_v1
 * sample_id: codenet_acbbcb8481aa2dbc_variant_a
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
unsigned int reduce_selected_gcd(const unsigned int *data, int len, int stride, unsigned int threshold, unsigned int *selected_count) {
    int i = 0;
    unsigned int acc = 0;
    unsigned int count = 0;

    if (len <= 0 || stride <= 0) {
        if (selected_count) {
            *selected_count = 0;
        }
        return 0;
    }

    while (i < len) {
        unsigned int v = *(data + i);

        if (v >= threshold) {
            if (acc == 0) {
                acc = v;
            } else {
                unsigned int a = acc;
                unsigned int b = v;
                while (b != 0) {
                    unsigned int r = a % b;
                    a = b;
                    b = r;
                }
                acc = a;
            }
            count += 1;
        }

        i += stride;
    }

    if (selected_count) {
        *selected_count = count;
    }

    return acc;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
unsigned int reduce_selected_gcd(const unsigned int *data, int len, int stride, unsigned int threshold,
                                 unsigned int *selected_count) {
    if (len <= 0 || stride <= 0) {
        if (selected_count) {
            *selected_count = 0;
        }
        return 0;
    }

    const uint32_t *base = (const uint32_t *)data;
    int positions = ((len - 1) / stride) + 1;
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)positions);

    vuint32m1_t vzero = __riscv_vmv_v_x_u32m1(0, vlmax);
    vuint32m1_t vone = __riscv_vmv_v_x_u32m1(1, vlmax);

    vuint32m1_t vgcd_acc = vzero;
    vuint32m1_t vcount_acc = vzero;
    vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(uint32_t);

    for (int p = 0; p < positions; p += (int)vlmax) {
        unsigned int remaining = (unsigned int)(positions - p);
        vbool32_t m_valid = __riscv_vmsltu_vx_u32m1_b32(vid, remaining, vlmax);

        ptrdiff_t start = (ptrdiff_t)p * (ptrdiff_t)stride;
        const uint32_t *ptr = base + start;
        vuint32m1_t v = __riscv_vlse32_v_u32m1_m(m_valid, ptr, byte_stride, vlmax);
        v = __riscv_vmerge_vvm_u32m1(vzero, v, m_valid, vlmax);

        vbool32_t msel;
        if (threshold == 0) {
            msel = m_valid;
        } else {
            msel = __riscv_vmsgeu_vx_u32m1_b32(v, threshold, vlmax);
        }

        vuint32m1_t vincr = __riscv_vmerge_vvm_u32m1(vzero, vone, msel, vlmax);
        vcount_acc = __riscv_vadd_vv_u32m1(vcount_acc, vincr, vlmax);

        vuint32m1_t vsel = __riscv_vmerge_vvm_u32m1(vzero, v, msel, vlmax);

        vuint32m1_t a = vgcd_acc;
        vuint32m1_t b = vsel;
        for (int iter = 0; iter < 64; ++iter) {
            vbool32_t mb = __riscv_vmsne_vx_u32m1_b32(b, 0, vlmax);
            vuint32m1_t b_safe = __riscv_vmerge_vvm_u32m1(vone, b, mb, vlmax);
            vuint32m1_t r = __riscv_vremu_vv_u32m1(a, b_safe, vlmax);
            a = __riscv_vmerge_vvm_u32m1(a, b, mb, vlmax);
            b = __riscv_vmerge_vvm_u32m1(b, r, mb, vlmax);
        }
        vgcd_acc = a;
    }

    vuint32m1_t red_count = __riscv_vredsum_vs_u32m1_u32m1(vcount_acc, vzero, vlmax);
    uint32_t count = __riscv_vmv_x_s_u32m1_u32(red_count);

    size_t vlred = vlmax;
    vuint32m1_t accv = vgcd_acc;
    while (vlred > 1) {
        size_t vl2 = (vlred + 1) / 2;
        vuint32m1_t upper = __riscv_vslidedown_vx_u32m1(accv, vl2, vlred);

        vuint32m1_t a = accv;
        vuint32m1_t b = upper;
        for (int iter = 0; iter < 64; ++iter) {
            vbool32_t mb = __riscv_vmsne_vx_u32m1_b32(b, 0, vl2);
            vuint32m1_t b_safe = __riscv_vmerge_vvm_u32m1(vone, b, mb, vl2);
            vuint32m1_t r = __riscv_vremu_vv_u32m1(a, b_safe, vl2);
            a = __riscv_vmerge_vvm_u32m1(a, b, mb, vl2);
            b = __riscv_vmerge_vvm_u32m1(b, r, mb, vl2);
        }
        accv = a;
        vlred = vl2;
    }

    uint32_t acc = __riscv_vmv_x_s_u32m1_u32(accv);

    if (selected_count) {
        *selected_count = count;
    }
    return acc;
}
