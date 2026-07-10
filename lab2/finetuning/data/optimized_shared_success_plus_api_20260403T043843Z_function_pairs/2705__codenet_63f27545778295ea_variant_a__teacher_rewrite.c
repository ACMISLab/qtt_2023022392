/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2705
 * Dataset record id: teacher::codenet_63f27545778295ea_variant_a::grounded_direct_v1
 * sample_id: codenet_63f27545778295ea_variant_a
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
int clamp_copy_stride(const int *src, int *dst, int n, int stride, int low, int high, long long *sum_clamped)
{
    long long sum = 0;
    int updated = 0;

    for (int i = 0; i < n; ++i) {
        int idx = i * stride;
        int v = src[idx];

        if (v < low) {
            v = low;
        } else if (v > high) {
            v = high;
        }

        if (dst[idx] != v) {
            dst[idx] = v;
            updated++;
        }

        sum += (long long)v;
    }

    if (sum_clamped != 0) {
        *sum_clamped = sum;
    }

    return updated;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int clamp_copy_stride(const int *src, int *dst, int n, int stride, int low, int high, long long *sum_clamped)
{
    long long sum = 0;
    int updated = 0;

    if (n <= 0) {
        if (sum_clamped != 0) {
            *sum_clamped = 0;
        }
        return 0;
    }

    if (stride == 0) {
        for (int i = 0; i < n; ++i) {
            int v = src[0];
            if (v < low) {
                v = low;
            } else if (v > high) {
                v = high;
            }
            if (dst[0] != v) {
                dst[0] = v;
                updated++;
            }
            sum += (long long)v;
        }
        if (sum_clamped != 0) {
            *sum_clamped = sum;
        }
        return updated;
    }
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int32_t);

    const size_t vlmax = __riscv_vsetvl_e64m1((size_t)-1);
    const vuint32mf2_t vid = __riscv_vid_v_u32mf2(vlmax);
    const vint32mf2_t vzero32 = __riscv_vmv_v_x_i32mf2(0, vlmax);
    const vint64m1_t vzero64 = __riscv_vmv_v_x_i64m1(0, vlmax);

    vint64m1_t vsum = vzero64;
    vint64m1_t vupd = vzero64;

    for (int i = 0; i < n; i += (int)vlmax) {
        size_t remaining = (size_t)(n - i);
        vbool64_t m_active = __riscv_vmsltu_vx_u32mf2_b64(vid, remaining, vlmax);

        const int32_t *src_base = (const int32_t *)(src + (ptrdiff_t)i * (ptrdiff_t)stride);
        int32_t *dst_base = (int32_t *)(dst + (ptrdiff_t)i * (ptrdiff_t)stride);

        vint32mf2_t v = __riscv_vlse32_v_i32mf2_m(m_active, src_base, byte_stride, vlmax);
        v = __riscv_vmerge_vvm_i32mf2(vzero32, v, m_active, vlmax);
        v = __riscv_vmax_vx_i32mf2(v, low, vlmax);
        v = __riscv_vmin_vx_i32mf2(v, high, vlmax);
        v = __riscv_vmerge_vvm_i32mf2(vzero32, v, m_active, vlmax);

        vint32mf2_t vold = __riscv_vlse32_v_i32mf2_m(m_active, dst_base, byte_stride, vlmax);
        vold = __riscv_vmerge_vvm_i32mf2(vzero32, vold, m_active, vlmax);
        vbool64_t m_changed = __riscv_vmsne_vv_i32mf2_b64(vold, v, vlmax);
        m_changed = __riscv_vmand_mm_b64(m_changed, m_active, vlmax);

        vint64m1_t vupd_inc = __riscv_vmerge_vxm_i64m1(vzero64, 1, m_changed, vlmax);
        vupd = __riscv_vadd_vv_i64m1(vupd, vupd_inc, vlmax);

        vint64m1_t v64 = __riscv_vsext_vf2_i64m1(v, vlmax);
        vsum = __riscv_vadd_vv_i64m1(vsum, v64, vlmax);

        __riscv_vsse32_v_i32mf2_m(m_active, dst_base, byte_stride, v, vlmax);
    }

    vint64m1_t vsum_red = __riscv_vredsum_vs_i64m1_i64m1(vsum, vzero64, vlmax);
    sum = (long long)__riscv_vmv_x_s_i64m1_i64(vsum_red);

    vint64m1_t vupd_red = __riscv_vredsum_vs_i64m1_i64m1(vupd, vzero64, vlmax);
    updated = (int)__riscv_vmv_x_s_i64m1_i64(vupd_red);

    if (sum_clamped != 0) {
        *sum_clamped = sum;
    }

    return updated;
}
