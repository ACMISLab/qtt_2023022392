/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1696
 * Dataset record id: teacher::codenet_3c43ba6e813607e7_variant_a::grounded_direct_v1
 * sample_id: codenet_3c43ba6e813607e7_variant_a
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
int strided_pow_conditional_reduce(const int *arr, int n, int stride, int base, int mo)
{
    int i = 0;
    long long total = 0;
    if (arr == 0 || n <= 0 || stride <= 0 || mo <= 1)
        return 0;
    while (i < n) {
        int value = *(arr + i * stride);
        unsigned int b = value < 0 ? (unsigned int)(-(long long)value) : (unsigned int)value;
        int a = base % mo;
        int ans = 1 % mo;
        if (a < 0)
            a += mo;
        while (b > 0) {
            if (b & 1U)
                ans = (int)((long long)ans * a % mo);
            a = (int)((long long)a * a % mo);
            b >>= 1U;
        }
        if ((*(arr + i * stride) & 1) != 0)
            total += ans;
        else
            total -= ans;
        i++;
    }
    total %= mo;
    if (total < 0)
        total += mo;
    return (int)total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int strided_pow_conditional_reduce(const int *arr, int n, int stride, int base, int mo)
{
    if (arr == 0 || n <= 0 || stride <= 0 || mo <= 1)
        return 0;

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    int a0 = base % mo;
    if (a0 < 0) a0 += mo;

    size_t vl = __riscv_vsetvl_e32m1((size_t)n);
    vuint32m1_t vid = __riscv_vid_v_u32m1(vl);

    __riscv_vsetvl_e64m2(vl);
    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vl);

    const uint64_t mo_u = (uint64_t)(unsigned)mo;
    const uint64_t a0_u = (uint64_t)(unsigned)a0;

    int i = 0;
    while (i < n) {
        int remaining = n - i;

        __riscv_vsetvl_e32m1(vl);
        vbool32_t mactive = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)remaining, vl);

        const int *p = arr + (ptrdiff_t)i * (ptrdiff_t)stride;
        vint32m1_t vval = __riscv_vlse32_v_i32m1_m(mactive, p, byte_stride, vl);
        vint32m1_t vzero32 = __riscv_vmv_v_x_i32m1(0, vl);
        vval = __riscv_vmerge_vvm_i32m1(vzero32, vval, mactive, vl);

        vint32m1_t vlsb = __riscv_vand_vx_i32m1(vval, 1, vl);
        vbool32_t modd = __riscv_vmsne_vx_i32m1_b32(vlsb, 0, vl);

        vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vval, 0, vl);
        vuint32m1_t vu = __riscv_vreinterpret_v_i32m1_u32m1(vval);
        vuint32m1_t vneg = __riscv_vrsub_vx_u32m1(vu, 0, vl);
        vuint32m1_t vb32 = __riscv_vmerge_vvm_u32m1(vu, vneg, mneg, vl);
        vuint64m2_t vb = __riscv_vwaddu_vx_u64m2(vb32, 0, vl);

        __riscv_vsetvl_e64m2(vl);
        vuint64m2_t va = __riscv_vmv_v_x_u64m2(a0_u, vl);
        vuint64m2_t vans = __riscv_vmv_v_x_u64m2(1ULL, vl);

        for (;;) {
            vbool32_t mnz = __riscv_vmsne_vx_u64m2_b32(vb, 0ULL, vl);
            long first = __riscv_vfirst_m_b32(mnz, vl);
            if (first < 0) break;

            vuint64m2_t vbit = __riscv_vand_vx_u64m2(vb, 1ULL, vl);
            vbool32_t mbit = __riscv_vmsne_vx_u64m2_b32(vbit, 0ULL, vl);

            vuint64m2_t prod = __riscv_vmul_vv_u64m2(vans, va, vl);
            prod = __riscv_vremu_vx_u64m2(prod, mo_u, vl);
            vans = __riscv_vmerge_vvm_u64m2(vans, prod, mbit, vl);

            vuint64m2_t sq = __riscv_vmul_vv_u64m2(va, va, vl);
            va = __riscv_vremu_vx_u64m2(sq, mo_u, vl);
            vb = __riscv_vsrl_vx_u64m2(vb, 1, vl);
        }

        vuint64m2_t vzero64 = __riscv_vmv_v_x_u64m2(0ULL, vl);
        vans = __riscv_vmerge_vvm_u64m2(vzero64, vans, mactive, vl);

        vint64m2_t vans_i = __riscv_vreinterpret_v_u64m2_i64m2(vans);
        vint64m2_t vneg_i = __riscv_vrsub_vx_i64m2(vans_i, 0, vl);
        vint64m2_t vcontrib = __riscv_vmerge_vvm_i64m2(vneg_i, vans_i, modd, vl);
        vacc = __riscv_vadd_vv_i64m2(vacc, vcontrib, vl);

        i += (int)vl;
    }

    __riscv_vsetvl_e64m2(vl);
    vint64m1_t vinit = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t vsum = __riscv_vredsum_vs_i64m2_i64m1(vacc, vinit, vl);
    long long total = __riscv_vmv_x_s_i64m1_i64(vsum);

    total %= mo;
    if (total < 0) total += mo;
    return (int)total;
}
