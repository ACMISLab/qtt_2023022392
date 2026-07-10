/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5495
 * Dataset record id: teacher::codenet_da75eadae49f93d0_variant_a::grounded_direct_v1
 * sample_id: codenet_da75eadae49f93d0_variant_a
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
int stride_gcd_conditional_reduce(const int *x, const int *y, int n, int stride, int threshold) {
    if (x == 0 || y == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int sum = 0;
    int qualified = 0;
    int idx = 0;

    while (idx < n) {
        int a = x[idx];
        int b = y[idx];

        if (a < 0) a = -a;
        if (b < 0) b = -b;

        int i = (a < b) ? a : b;
        int tmp = a;
        int g = 0;

        while (i > 0) {
            if (tmp % i == 0 && b % i == 0) {
                g = i;
                break;
            }
            i--;
        }

        if (g >= threshold) {
            sum += g;
            qualified++;
        } else if (((a + b) & 1) == 0) {
            sum += 1;
        }

        idx += stride;
    }

    return (qualified > 0) ? (sum / qualified) : sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stride_gcd_conditional_reduce(const int *x, const int *y, int n, int stride, int threshold)
{
    if (x == 0 || y == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    const int count = (n - 1) / stride + 1;
    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    const vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);

    vint32m1_t vsum_acc = vzero;
    vint32m1_t vqual_acc = vzero;

    for (int pos = 0; pos < count; pos += (int)vlmax) {
        const size_t remaining = (size_t)(count - pos);
        vbool32_t m_active = __riscv_vmsltu_vx_u32m1_b32(vid, remaining, vlmax);

        const int *px = x + (ptrdiff_t)pos * (ptrdiff_t)stride;
        const int *py = y + (ptrdiff_t)pos * (ptrdiff_t)stride;

        vint32m1_t vx = __riscv_vlse32_v_i32m1_m(m_active, px, byte_stride, vlmax);
        vint32m1_t vy = __riscv_vlse32_v_i32m1_m(m_active, py, byte_stride, vlmax);
        vx = __riscv_vmerge_vvm_i32m1(vzero, vx, m_active, vlmax);
        vy = __riscv_vmerge_vvm_i32m1(vzero, vy, m_active, vlmax);

        vbool32_t mx_neg = __riscv_vmslt_vx_i32m1_b32(vx, 0, vlmax);
        vbool32_t my_neg = __riscv_vmslt_vx_i32m1_b32(vy, 0, vlmax);
        vint32m1_t vx_abs = __riscv_vmerge_vvm_i32m1(vx, __riscv_vneg_v_i32m1(vx, vlmax), mx_neg, vlmax);
        vint32m1_t vy_abs = __riscv_vmerge_vvm_i32m1(vy, __riscv_vneg_v_i32m1(vy, vlmax), my_neg, vlmax);

        vint32m1_t a = vx_abs;
        vint32m1_t b = vy_abs;
        vbool32_t gcd_active = __riscv_vmsne_vx_i32m1_b32(b, 0, vlmax);
        while (__riscv_vcpop_m_b32(gcd_active, vlmax) != 0) {
            vint32m1_t rem = __riscv_vrem_vv_i32m1_m(gcd_active, a, b, vlmax);
            a = __riscv_vmerge_vvm_i32m1(a, b, gcd_active, vlmax);
            b = __riscv_vmerge_vvm_i32m1(b, rem, gcd_active, vlmax);
            gcd_active = __riscv_vmsne_vx_i32m1_b32(b, 0, vlmax);
        }

        vbool32_t m_x_nz = __riscv_vmsne_vx_i32m1_b32(vx_abs, 0, vlmax);
        vbool32_t m_y_nz = __riscv_vmsne_vx_i32m1_b32(vy_abs, 0, vlmax);
        vbool32_t m_nz = __riscv_vmand_mm_b32(m_x_nz, m_y_nz, vlmax);
        vint32m1_t vg = __riscv_vmerge_vvm_i32m1(vzero, a, m_nz, vlmax);

        vbool32_t m_ge = __riscv_vmsge_vx_i32m1_b32(vg, threshold, vlmax);
        m_ge = __riscv_vmand_mm_b32(m_ge, m_active, vlmax);

        vint32m1_t vab_sum = __riscv_vadd_vv_i32m1(vx_abs, vy_abs, vlmax);
        vint32m1_t vpar = __riscv_vand_vx_i32m1(vab_sum, 1, vlmax);
        vbool32_t m_even = __riscv_vmseq_vx_i32m1_b32(vpar, 0, vlmax);
        vbool32_t m_else = __riscv_vmand_mm_b32(m_active, m_even, vlmax);
        m_else = __riscv_vmand_mm_b32(m_else, __riscv_vmnot_m_b32(m_ge, vlmax), vlmax);

        vint32m1_t vadd_g = __riscv_vmerge_vvm_i32m1(vzero, vg, m_ge, vlmax);
        vint32m1_t vadd_1 = __riscv_vmerge_vxm_i32m1(vzero, 1, m_else, vlmax);
        vsum_acc = __riscv_vadd_vv_i32m1(vsum_acc, vadd_g, vlmax);
        vsum_acc = __riscv_vadd_vv_i32m1(vsum_acc, vadd_1, vlmax);

        vint32m1_t vq_inc = __riscv_vmerge_vxm_i32m1(vzero, 1, m_ge, vlmax);
        vqual_acc = __riscv_vadd_vv_i32m1(vqual_acc, vq_inc, vlmax);
    }

    vint32m1_t vsum_red = __riscv_vredsum_vs_i32m1_i32m1(vsum_acc, vzero, vlmax);
    int sum = __riscv_vmv_x_s_i32m1_i32(vsum_red);

    vint32m1_t vqual_red = __riscv_vredsum_vs_i32m1_i32m1(vqual_acc, vzero, vlmax);
    int qualified = __riscv_vmv_x_s_i32m1_i32(vqual_red);

    return (qualified > 0) ? (sum / qualified) : sum;
}
