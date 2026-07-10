/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5464
 * Dataset record id: teacher::codenet_d957ad9ecae286c0_variant_a::grounded_direct_v1
 * sample_id: codenet_d957ad9ecae286c0_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_retry_fission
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
int gcd_reduce_stride(const int *arr, int n, int stride)
{
    if (arr == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int i = 0;
    int x = *(arr + i * stride);
    if (x < 0) {
        x = -x;
    }

    i = 1;
    while (i < n) {
        int y = arr[i * stride];
        if (y < 0) {
            y = -y;
        }

        int a = x;
        int b = y;
        while (b > 0) {
            int r = a % b;
            a = b;
            b = r;
        }

        x = a;
        i++;
    }

    return x;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int gcd_reduce_stride(const int *arr, int n, int stride)
{
    if (arr == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    size_t remaining = (size_t)n;
    size_t vlmax = __riscv_vsetvl_e32m1(remaining);
    vint32m1_t gvec = __riscv_vmv_v_x_i32m1(0, vlmax);

    int idx = 0;
    while (remaining > 0) {
        size_t vl = __riscv_vsetvl_e32m1(remaining);
        vint32m1_t v = __riscv_vlse32_v_i32m1(arr + (ptrdiff_t)idx * (ptrdiff_t)stride, byte_stride, vl);

        vbool32_t m_neg = __riscv_vmslt_vx_i32m1_b32(v, 0, vl);
        vint32m1_t vneg = __riscv_vrsub_vx_i32m1(v, 0, vl);
        vint32m1_t vb0 = __riscv_vmerge_vvm_i32m1(v, vneg, m_neg, vl);

        vint32m1_t va = gvec;
        vint32m1_t vb = vb0;
        vbool32_t active = __riscv_vmsne_vx_i32m1_b32(vb, 0, vl);

        while (__riscv_vcpop_m_b32(active, vl) != 0) {
            vint32m1_t rem = __riscv_vrem_vv_i32m1_m(active, va, vb, vl);
            va = __riscv_vmerge_vvm_i32m1(va, vb, active, vl);
            vb = __riscv_vmerge_vvm_i32m1(vb, rem, active, vl);
            active = __riscv_vmsne_vx_i32m1_b32(vb, 0, vl);
        }

        gvec = va;
        idx += (int)vl;
        remaining -= vl;
    }

    (void)__riscv_vsetvl_e32m1(vlmax);
    vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);

    for (uint32_t step = 1; step < (uint32_t)vlmax; step <<= 1) {
        vint32m1_t shifted = __riscv_vslidedown_vx_i32m1(gvec, (long)step, vlmax);

        vuint32m1_t idx2 = __riscv_vadd_vx_u32m1(vid, step, vlmax);
        vbool32_t m_in = __riscv_vmsltu_vx_u32m1_b32(idx2, (uint32_t)vlmax, vlmax);

        vuint32m1_t mod = __riscv_vand_vx_u32m1(vid, (uint32_t)((step << 1) - 1u), vlmax);
        vbool32_t m_mod0 = __riscv_vmseq_vx_u32m1_b32(mod, 0u, vlmax);

        vbool32_t m_upd = __riscv_vmand_mm_b32(m_in, m_mod0, vlmax);

        vint32m1_t va = gvec;
        vint32m1_t vb = shifted;
        vbool32_t active = __riscv_vmand_mm_b32(__riscv_vmsne_vx_i32m1_b32(vb, 0, vlmax), m_upd, vlmax);

        while (__riscv_vcpop_m_b32(active, vlmax) != 0) {
            vint32m1_t rem = __riscv_vrem_vv_i32m1_m(active, va, vb, vlmax);
            va = __riscv_vmerge_vvm_i32m1(va, vb, active, vlmax);
            vb = __riscv_vmerge_vvm_i32m1(vb, rem, active, vlmax);
            active = __riscv_vmand_mm_b32(__riscv_vmsne_vx_i32m1_b32(vb, 0, vlmax), m_upd, vlmax);
        }

        gvec = __riscv_vmerge_vvm_i32m1(gvec, va, m_upd, vlmax);
    }

    int g = __riscv_vmv_x_s_i32m1_i32(gvec);
    if (g < 0) {
        g = -g;
    }
    return g;
}
