/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6981
 * Dataset record id: teacher::codenet_9cd3863daf028468_variant_a::grounded_direct_v1
 * sample_id: codenet_9cd3863daf028468_variant_a
 * split: val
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
long long reduce_strided_digit_score(const int *input, int length, int stride, int *status) {
    int i = 0;
    long long total = 0;

    if (input == 0 || status == 0 || length <= 0 || stride <= 0) {
        return 0;
    }

    while (i < length) {
        const int *ptr = input + i * stride;
        long long value = (long long)(*ptr);
        long long magnitude = value < 0 ? -value : value;
        int digits = 1;

        while (magnitude >= 10) {
            magnitude /= 10;
            ++digits;
        }

        if (((*ptr) & 1) == 0 && digits >= 2) {
            total += value * digits;
            status[i] = digits;
        } else {
            total -= value;
            status[i] = -digits;
        }

        ++i;
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long reduce_strided_digit_score(const int *input, int length, int stride, int *status)
{
    if (input == 0 || status == 0 || length <= 0 || stride <= 0)
        return 0;

    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)length);
    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

    int i = 0;
    while (i < length) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(length - i));
        const int *base = input + (ptrdiff_t)i * (ptrdiff_t)stride;

        vint32m1_t x = __riscv_vlse32_v_i32m1(base, byte_stride, vl);

        vint32m1_t sign = __riscv_vsra_vx_i32m1(x, 31, vl);
        vint32m1_t mag = __riscv_vxor_vv_i32m1(x, sign, vl);
        mag = __riscv_vsub_vv_i32m1(mag, sign, vl);

        vint32m1_t vzero32 = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t digits = __riscv_vmv_v_x_i32m1(1, vl);

        vbool32_t m;
        m = __riscv_vmsge_vx_i32m1_b32(mag, 10, vl);
        digits = __riscv_vadd_vv_i32m1(digits, __riscv_vmerge_vxm_i32m1(vzero32, 1, m, vl), vl);
        m = __riscv_vmsge_vx_i32m1_b32(mag, 100, vl);
        digits = __riscv_vadd_vv_i32m1(digits, __riscv_vmerge_vxm_i32m1(vzero32, 1, m, vl), vl);
        m = __riscv_vmsge_vx_i32m1_b32(mag, 1000, vl);
        digits = __riscv_vadd_vv_i32m1(digits, __riscv_vmerge_vxm_i32m1(vzero32, 1, m, vl), vl);
        m = __riscv_vmsge_vx_i32m1_b32(mag, 10000, vl);
        digits = __riscv_vadd_vv_i32m1(digits, __riscv_vmerge_vxm_i32m1(vzero32, 1, m, vl), vl);
        m = __riscv_vmsge_vx_i32m1_b32(mag, 100000, vl);
        digits = __riscv_vadd_vv_i32m1(digits, __riscv_vmerge_vxm_i32m1(vzero32, 1, m, vl), vl);
        m = __riscv_vmsge_vx_i32m1_b32(mag, 1000000, vl);
        digits = __riscv_vadd_vv_i32m1(digits, __riscv_vmerge_vxm_i32m1(vzero32, 1, m, vl), vl);
        m = __riscv_vmsge_vx_i32m1_b32(mag, 10000000, vl);
        digits = __riscv_vadd_vv_i32m1(digits, __riscv_vmerge_vxm_i32m1(vzero32, 1, m, vl), vl);
        m = __riscv_vmsge_vx_i32m1_b32(mag, 100000000, vl);
        digits = __riscv_vadd_vv_i32m1(digits, __riscv_vmerge_vxm_i32m1(vzero32, 1, m, vl), vl);
        m = __riscv_vmsge_vx_i32m1_b32(mag, 1000000000, vl);
        digits = __riscv_vadd_vv_i32m1(digits, __riscv_vmerge_vxm_i32m1(vzero32, 1, m, vl), vl);

        vbool32_t mintmin = __riscv_vmseq_vx_i32m1_b32(x, (int)0x80000000u, vl);
        digits = __riscv_vmerge_vxm_i32m1(digits, 10, mintmin, vl);

        vint32m1_t lowbit = __riscv_vand_vx_i32m1(x, 1, vl);
        vbool32_t meven = __riscv_vmseq_vx_i32m1_b32(lowbit, 0, vl);
        vbool32_t md2 = __riscv_vmsge_vx_i32m1_b32(digits, 2, vl);
        vbool32_t mgood = __riscv_vmand_mm_b32(meven, md2, vl);

        vint32m1_t negdigits = __riscv_vneg_v_i32m1(digits, vl);
        vint32m1_t st = __riscv_vmerge_vvm_i32m1(negdigits, digits, mgood, vl);
        __riscv_vse32_v_i32m1(status + i, st, vl);

        vint64m2_t good = __riscv_vwmul_vv_i64m2(x, digits, vl);
        vint64m2_t bad = __riscv_vwmul_vx_i64m2(x, -1, vl);
        vint64m2_t contrib = __riscv_vmerge_vvm_i64m2(bad, good, mgood, vl);
        vacc = __riscv_vadd_vv_i64m2(vacc, contrib, vl);

        i += (int)vl;
    }

    (void)__riscv_vsetvl_e64m2(vlmax);
    vint64m1_t zero64 = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t red = __riscv_vredsum_vs_i64m2_i64m1(vacc, zero64, vlmax);
    return (long long)__riscv_vmv_x_s_i64m1_i64(red);
}
