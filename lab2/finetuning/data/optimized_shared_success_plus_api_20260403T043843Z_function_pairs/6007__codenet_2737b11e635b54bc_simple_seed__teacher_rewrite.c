/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6007
 * Dataset record id: teacher::codenet_2737b11e635b54bc_simple_seed::whitelist_strict_v1
 * sample_id: codenet_2737b11e635b54bc_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
long long simple_seed(const int *restrict a, int h) {
    long long tmp = 0;
    int i = 0;
    while (i < h) {
        int j = 0;
        while (j < 5) {
            int v = a[i * 5 + j];
            int k = j;
            while (v != 0 && k < 4 && a[i * 5 + (k + 1)] == v) {
                ++k;
            }
            if (v != 0 && k - j >= 2) {
                tmp += (long long)v * (long long)(k - j + 1);
            }
            ++j;
        }
        ++i;
    }
    return tmp;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long simple_seed(const int *restrict a, int h)
{
    if (h <= 0) {
        return 0;
    }

    const int32_t *base = (const int32_t *)(const void *)a;
    const size_t n = (size_t)h;

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);
    const long long row_stride = (long long)5 * (long long)sizeof(int32_t);

    size_t i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1(n - i);
        const int32_t *row = base + i * 5;

        vint32m1_t c0 = __riscv_vlse32_v_i32m1(row + 0, row_stride, vl);
        vint32m1_t c1 = __riscv_vlse32_v_i32m1(row + 1, row_stride, vl);
        vint32m1_t c2 = __riscv_vlse32_v_i32m1(row + 2, row_stride, vl);
        vint32m1_t c3 = __riscv_vlse32_v_i32m1(row + 3, row_stride, vl);
        vint32m1_t c4 = __riscv_vlse32_v_i32m1(row + 4, row_stride, vl);

        vbool32_t eq01 = __riscv_vmseq_vv_i32m1_b32(c0, c1, vl);
        vbool32_t eq12 = __riscv_vmseq_vv_i32m1_b32(c1, c2, vl);
        vbool32_t eq23 = __riscv_vmseq_vv_i32m1_b32(c2, c3, vl);
        vbool32_t eq34 = __riscv_vmseq_vv_i32m1_b32(c3, c4, vl);

        vbool32_t m012 = __riscv_vmand_mm_b32(eq01, eq12, vl);
        vbool32_t m0123 = __riscv_vmand_mm_b32(m012, eq23, vl);
        vbool32_t m01234 = __riscv_vmand_mm_b32(m0123, eq34, vl);

        vbool32_t m123 = __riscv_vmand_mm_b32(eq12, eq23, vl);
        vbool32_t m1234 = __riscv_vmand_mm_b32(m123, eq34, vl);

        vbool32_t m234 = __riscv_vmand_mm_b32(eq23, eq34, vl);

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);

        vint32m1_t len0 = __riscv_vmv_v_x_i32m1(1, vl);
        len0 = __riscv_vadd_vv_i32m1(len0, __riscv_vmerge_vxm_i32m1(vzero, 1, eq01, vl), vl);
        len0 = __riscv_vadd_vv_i32m1(len0, __riscv_vmerge_vxm_i32m1(vzero, 1, m012, vl), vl);
        len0 = __riscv_vadd_vv_i32m1(len0, __riscv_vmerge_vxm_i32m1(vzero, 1, m0123, vl), vl);
        len0 = __riscv_vadd_vv_i32m1(len0, __riscv_vmerge_vxm_i32m1(vzero, 1, m01234, vl), vl);

        vint32m1_t len1 = __riscv_vmv_v_x_i32m1(1, vl);
        len1 = __riscv_vadd_vv_i32m1(len1, __riscv_vmerge_vxm_i32m1(vzero, 1, eq12, vl), vl);
        len1 = __riscv_vadd_vv_i32m1(len1, __riscv_vmerge_vxm_i32m1(vzero, 1, m123, vl), vl);
        len1 = __riscv_vadd_vv_i32m1(len1, __riscv_vmerge_vxm_i32m1(vzero, 1, m1234, vl), vl);

        vint32m1_t len2 = __riscv_vmv_v_x_i32m1(1, vl);
        len2 = __riscv_vadd_vv_i32m1(len2, __riscv_vmerge_vxm_i32m1(vzero, 1, eq23, vl), vl);
        len2 = __riscv_vadd_vv_i32m1(len2, __riscv_vmerge_vxm_i32m1(vzero, 1, m234, vl), vl);

        vbool32_t m0 = __riscv_vmand_mm_b32(__riscv_vmsne_vx_i32m1_b32(c0, 0, vl), __riscv_vmsge_vx_i32m1_b32(len0, 3, vl), vl);
        vbool32_t m1 = __riscv_vmand_mm_b32(__riscv_vmsne_vx_i32m1_b32(c1, 0, vl), __riscv_vmsge_vx_i32m1_b32(len1, 3, vl), vl);
        vbool32_t m2 = __riscv_vmand_mm_b32(__riscv_vmsne_vx_i32m1_b32(c2, 0, vl), __riscv_vmsge_vx_i32m1_b32(len2, 3, vl), vl);

        vint32m1_t len0u = __riscv_vmerge_vvm_i32m1(vzero, len0, m0, vl);
        vint32m1_t len1u = __riscv_vmerge_vvm_i32m1(vzero, len1, m1, vl);
        vint32m1_t len2u = __riscv_vmerge_vvm_i32m1(vzero, len2, m2, vl);

        vint64m2_t prod0 = __riscv_vwmul_vv_i64m2(c0, len0u, vl);
        vint64m2_t prod1 = __riscv_vwmul_vv_i64m2(c1, len1u, vl);
        vint64m2_t prod2 = __riscv_vwmul_vv_i64m2(c2, len2u, vl);

        vint64m2_t sum = __riscv_vadd_vv_i64m2(prod0, prod1, vl);
        sum = __riscv_vadd_vv_i64m2(sum, prod2, vl);
        vacc = __riscv_vadd_vv_i64m2(vacc, sum, vl);

        i += vl;
    }

    vint64m1_t zero = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t red = __riscv_vredsum_vs_i64m2_i64m1(vacc, zero, vlmax);
    return (long long)__riscv_vmv_x_s_i64m1_i64(red);
}
