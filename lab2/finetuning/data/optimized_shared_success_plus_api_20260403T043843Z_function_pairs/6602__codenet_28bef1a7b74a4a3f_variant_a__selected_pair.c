/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6602
 * Dataset record id: chosen::codenet_28bef1a7b74a4a3f_variant_a
 * sample_id: codenet_28bef1a7b74a4a3f_variant_a
 * split: val
 * source: selected_pair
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
int copy_clamped_stride(const int *src, int *dst, int count, int stride, int low, int high) {
    int changed = 0;
    for (int i = 0; i < count; ++i) {
        int idx = i * stride;
        int v = src[idx];
        if (v < low) {
            dst[idx] = low;
            changed += 1;
        } else if (v > high) {
            dst[idx] = high;
            changed += 1;
        } else {
            dst[idx] = v;
        }
    }
    return changed;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int copy_clamped_stride(const int *src, int *dst, int count, int stride, int low, int high)
{
    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    const size_t vlmax = __riscv_vsetvlmax_e32m1();
    vuint32m1_t vacc = __riscv_vmv_v_x_u32m1(0, vlmax);

    for (int i = 0; i < count; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - i));
        const ptrdiff_t base_off = (ptrdiff_t)i * (ptrdiff_t)stride;

        const int32_t *src_base = (const int32_t *)(src + base_off);
        int32_t *dst_base = (int32_t *)(dst + base_off);

        vint32m1_t v = __riscv_vlse32_v_i32m1(src_base, byte_stride, vl);
        vbool32_t m_lt = __riscv_vmslt_vx_i32m1_b32(v, low, vl);
        vbool32_t m_gt = __riscv_vmsgt_vx_i32m1_b32(v, high, vl);
        vbool32_t m_ch = __riscv_vmor_mm_b32(m_lt, m_gt, vl);

        vint32m1_t vclamp = __riscv_vmax_vx_i32m1(v, low, vl);
        vclamp = __riscv_vmin_vx_i32m1(vclamp, high, vl);
        __riscv_vsse32_v_i32m1(dst_base, byte_stride, vclamp, vl);

        vacc = __riscv_vadd_vx_u32m1_m(m_ch, vacc, 1u, vl);
        i += (int)vl;
    }

    vuint32m1_t vinit = __riscv_vmv_v_x_u32m1(0, 1);
    vuint32m1_t vsum = __riscv_vredsum_vs_u32m1_u32m1(vacc, vinit, vlmax);
    return (int)__riscv_vmv_x_s_u32m1_u32(vsum);
}
