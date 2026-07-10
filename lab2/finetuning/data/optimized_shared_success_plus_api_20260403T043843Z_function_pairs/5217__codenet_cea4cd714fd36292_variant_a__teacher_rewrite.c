/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5217
 * Dataset record id: teacher::codenet_cea4cd714fd36292_variant_a::grounded_direct_v1
 * sample_id: codenet_cea4cd714fd36292_variant_a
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
int reduce_stride_gcd_and_adjust(int *data, int *flags, int n, int stride, int min_abs)
{
    if (data == 0 || flags == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int i = 0;
    int g = 0;

    while (i < n) {
        int v = *(data + i);
        if (v < 0) {
            v = -v;
        }

        if (v >= min_abs) {
            if (g == 0) {
                g = v;
            } else {
                int x = g;
                int y = v;
                while (y > 0) {
                    int r = x % y;
                    x = y;
                    y = r;
                }
                g = x;
            }
        }

        i += stride;
    }

    i = 0;
    while (i < n) {
        *(flags + i) = 0;
        i += 1;
    }

    if (g == 0) {
        return 0;
    }

    i = 0;
    while (i < n) {
        int raw = *(data + i);
        int v = raw < 0 ? -raw : raw;

        if (v >= min_abs && (v % g) != 0) {
            int adjusted = v - (v % g);
            *(data + i) = raw < 0 ? -adjusted : adjusted;
            *(flags + i) = 1;
        }

        i += stride;
    }

    return g;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reduce_stride_gcd_and_adjust(int *data, int *flags, int n, int stride, int min_abs)
{
    if (data == 0 || flags == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int g = 0;
    for (int i = 0; i < n; i += stride) {
        int v = data[i];
        if (v < 0) {
            v = -v;
        }

        if (v >= min_abs) {
            if (g == 0) {
                g = v;
            } else {
                int x = g;
                int y = v;
                while (y > 0) {
                    int r = x % y;
                    x = y;
                    y = r;
                }
                g = x;
            }
        }
    }

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(flags + i, vzero, vl);
        i += (int)vl;
    }

    if (g == 0) {
        return 0;
    }

    int count = (n - 1) / stride + 1;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    uint32_t gu = (uint32_t)g;

    for (int s = 0; s < count; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - s));

        vint32m1_t vraw = __riscv_vlse32_v_i32m1(data + (ptrdiff_t)s * (ptrdiff_t)stride, byte_stride, vl);

        vuint32m1_t vux = __riscv_vreinterpret_v_i32m1_u32m1(vraw);
        vuint32m1_t vsgn = __riscv_vsrl_vx_u32m1(vux, 31, vl);
        vuint32m1_t vzero_u32 = __riscv_vmv_v_x_u32m1(0, vl);
        vuint32m1_t vmsk = __riscv_vsub_vv_u32m1(vzero_u32, vsgn, vl);
        vuint32m1_t vabsu = __riscv_vsub_vv_u32m1(__riscv_vxor_vv_u32m1(vux, vmsk, vl), vmsk, vl);

        vbool32_t m_ge;
        if (min_abs <= 0) {
            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            m_ge = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)vl, vl);
        } else {
            m_ge = __riscv_vmsgeu_vx_u32m1_b32(vabsu, (uint32_t)min_abs, vl);
        }

        vuint32m1_t vrem = __riscv_vremu_vx_u32m1(vabsu, gu, vl);
        vbool32_t m_rem = __riscv_vmsne_vx_u32m1_b32(vrem, 0u, vl);
        vbool32_t m_upd = __riscv_vmand_mm_b32(m_ge, m_rem, vl);

        vuint32m1_t vadj_u = __riscv_vsub_vv_u32m1(vabsu, vrem, vl);
        vint32m1_t vadj = __riscv_vreinterpret_v_u32m1_i32m1(vadj_u);

        vbool32_t m_neg = __riscv_vmslt_vx_i32m1_b32(vraw, 0, vl);
        vint32m1_t vzero32 = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vnegadj = __riscv_vsub_vv_i32m1(vzero32, vadj, vl);
        vint32m1_t vadj_signed = __riscv_vmerge_vvm_i32m1(vadj, vnegadj, m_neg, vl);

        vint32m1_t vout = __riscv_vmerge_vvm_i32m1(vraw, vadj_signed, m_upd, vl);

        vint32m1_t vflag = __riscv_vmv_v_x_i32m1(0, vl);
        vflag = __riscv_vadd_vx_i32m1_m(m_upd, vflag, 1, vl);

        __riscv_vsse32_v_i32m1(data + (ptrdiff_t)s * (ptrdiff_t)stride, byte_stride, vout, vl);
        __riscv_vsse32_v_i32m1(flags + (ptrdiff_t)s * (ptrdiff_t)stride, byte_stride, vflag, vl);

        s += (int)vl;
    }

    return g;
}
