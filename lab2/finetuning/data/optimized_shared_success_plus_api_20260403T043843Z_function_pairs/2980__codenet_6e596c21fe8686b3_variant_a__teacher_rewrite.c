/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2980
 * Dataset record id: teacher::codenet_6e596c21fe8686b3_variant_a::grounded_direct_v1
 * sample_id: codenet_6e596c21fe8686b3_variant_a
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
int stride_gcd_reduce(const int *src, int n, int stride, int threshold, int *marks) {
    if (src == 0 || marks == 0 || n <= 1 || stride <= 0) {
        return 0;
    }

    int i = 0;
    int m = 0;
    int score = 0;

    while (i + stride < n) {
        int a = src[i];
        int b = src[i + stride];

        if (a < 0) a = -a;
        if (b < 0) b = -b;

        while (b != 0) {
            int r = a % b;
            a = b;
            b = r;
        }

        if (a >= threshold) {
            marks[m] = 1;
            score += a;
        } else {
            marks[m] = 0;
            score -= a;
        }

        i += stride;
        m++;
    }

    return score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stride_gcd_reduce(const int *src, int n, int stride, int threshold, int *marks)
{
    if (src == 0 || marks == 0 || n <= 1 || stride <= 0) {
        return 0;
    }

    int count = (n - 1) / stride;
    if (count <= 0) {
        return 0;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint32m1_t vscore = __riscv_vmv_v_x_i32m1(0, vlmax);

    int m = 0;
    while (m < count) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - m));

        const int *abase = src + (ptrdiff_t)m * (ptrdiff_t)stride;
        const int *bbase = src + (ptrdiff_t)(m + 1) * (ptrdiff_t)stride;
        vint32m1_t va = __riscv_vlse32_v_i32m1((const int32_t *)abase, byte_stride, vl);
        vint32m1_t vb = __riscv_vlse32_v_i32m1((const int32_t *)bbase, byte_stride, vl);

        vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(va, 0, vl);
        va = __riscv_vmerge_vvm_i32m1(va, __riscv_vneg_v_i32m1(va, vl), mneg, vl);
        mneg = __riscv_vmslt_vx_i32m1_b32(vb, 0, vl);
        vb = __riscv_vmerge_vvm_i32m1(vb, __riscv_vneg_v_i32m1(vb, vl), mneg, vl);

        const vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
        vint32m1_t a = va;
        vint32m1_t b = vb;
        while (1) {
            vbool32_t bnz = __riscv_vmsne_vx_i32m1_b32(b, 0, vl);
            if (__riscv_vcpop_m_b32(bnz, vl) == 0) {
                break;
            }

            vbool32_t bz = __riscv_vmseq_vx_i32m1_b32(b, 0, vl);
            vint32m1_t b_safe = __riscv_vmerge_vvm_i32m1(b, vone, bz, vl);
            vint32m1_t rem = __riscv_vrem_vv_i32m1(a, b_safe, vl);

            a = __riscv_vmerge_vvm_i32m1(a, b, bnz, vl);
            b = __riscv_vmerge_vvm_i32m1(b, rem, bnz, vl);
        }
        const vint32m1_t vgcd = a;

        vbool32_t mge = __riscv_vmsge_vx_i32m1_b32(vgcd, threshold, vl);
        vint32m1_t vmarks =
            __riscv_vmerge_vvm_i32m1(__riscv_vmv_v_x_i32m1(0, vl), __riscv_vmv_v_x_i32m1(1, vl), mge, vl);
        __riscv_vse32_v_i32m1((int32_t *)(marks + m), vmarks, vl);

        vint32m1_t vneg_g = __riscv_vneg_v_i32m1(vgcd, vl);
        vint32m1_t vcontrib = __riscv_vmerge_vvm_i32m1(vneg_g, vgcd, mge, vl);
        vscore = __riscv_vadd_vv_i32m1(vscore, vcontrib, vl);

        m += (int)vl;
    }

    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    const vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vscore, vzero, vlmax);
    int32_t score = 0;
    __riscv_vse32_v_i32m1(&score, vred, 1);
    return (int)score;
}
