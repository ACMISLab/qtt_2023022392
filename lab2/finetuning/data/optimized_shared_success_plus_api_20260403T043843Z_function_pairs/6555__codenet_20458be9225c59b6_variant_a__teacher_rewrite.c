/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6555
 * Dataset record id: teacher::codenet_20458be9225c59b6_variant_a::invalid_symbol_blacklist_retry_v1
 * sample_id: codenet_20458be9225c59b6_variant_a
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
int stride_threshold_reduce(const int *arr, int n, int stride, int threshold, int used[10], long long *sum_out) {
    if (!arr || !used || !sum_out || n <= 0) {
        if (sum_out) {
            *sum_out = 0;
        }
        return 0;
    }

    if (stride <= 0) {
        stride = 1;
    }

    for (int i = 0; i < 10; ++i) {
        used[i] = 0;
    }

    long long acc = 0;
    int unique = 0;

    for (int i = 0; i < n; i += stride) {
        int v = *(arr + i);
        int diff = v - threshold;
        int mag = diff < 0 ? -diff : diff;
        int bucket = mag % 10;

        if (v >= threshold) {
            acc += (long long)v;
            if (!used[bucket]) {
                used[bucket] = 1;
                ++unique;
            }
        } else {
            acc -= (long long)(threshold - v);
        }
    }

    *sum_out = acc;
    return unique;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stride_threshold_reduce(const int *arr, int n, int stride, int threshold, int used[10], long long *sum_out)
{
    if (!arr || !used || !sum_out || n <= 0) {
        if (sum_out) {
            *sum_out = 0;
        }
        return 0;
    }

    if (stride <= 0) {
        stride = 1;
    }

    for (int i = 0; i < 10; ++i) {
        used[i] = 0;
    }

    int count = (n + stride - 1) / stride;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint32m1_t vzero32 = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vbits_acc = vzero32;
    vint32m1_t vcount_lt_acc = vzero32;
    vint64m2_t vsum_acc = __riscv_vmv_v_x_i64m2(0, vlmax);
    vint64m1_t vzero64_r = __riscv_vmv_v_x_i64m1(0, vlmax);

    for (int k = 0; k < count; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - k));
        const int *base = arr + (ptrdiff_t)k * (ptrdiff_t)stride;
        vint32m1_t v = __riscv_vlse32_v_i32m1((const int32_t *)base, byte_stride, vl);

        vbool32_t mlt = __riscv_vmslt_vx_i32m1_b32(v, threshold, vl);
        vcount_lt_acc = __riscv_vadd_vx_i32m1_m(mlt, vcount_lt_acc, 1, vl);

        vint64m2_t vw = __riscv_vwadd_vx_i64m2(v, 0, vl);
        vsum_acc = __riscv_vadd_vv_i64m2(vsum_acc, vw, vl);

        vbool32_t mge = __riscv_vmsge_vx_i32m1_b32(v, threshold, vl);
        vint32m1_t vdiff = __riscv_vsub_vx_i32m1(v, threshold, vl);
        vint32m1_t vsign = __riscv_vsra_vx_i32m1(vdiff, 31, vl);
        vint32m1_t vtmp = __riscv_vxor_vv_i32m1(vdiff, vsign, vl);
        vint32m1_t vmag = __riscv_vsub_vv_i32m1(vtmp, vsign, vl);

        vint32m1_t vbucket = __riscv_vrem_vx_i32m1(vmag, 10, vl);
        for (int b = 0; b < 10; ++b) {
            vbool32_t mb = __riscv_vmseq_vx_i32m1_b32(vbucket, b, vl);
            mb = __riscv_vmand_mm_b32(mb, mge, vl);
            vint32m1_t vconst = __riscv_vmv_v_x_i32m1(1 << b, vl);
            vbits_acc = __riscv_vor_vv_i32m1_m(mb, vbits_acc, vconst, vl);
        }

        k += (int)vl;
    }

    vint64m1_t vsum = __riscv_vredsum_vs_i64m2_i64m1(vsum_acc, vzero64_r, vlmax);
    long long sum_v = __riscv_vmv_x_s_i64m1_i64(vsum);

    vint32m1_t vcnt = __riscv_vredsum_vs_i32m1_i32m1(vcount_lt_acc, vzero32, vlmax);
    int count_lt = __riscv_vmv_x_s_i32m1_i32(vcnt);

    long long acc = sum_v - (long long)threshold * (long long)count_lt;

    vint32m1_t vbits = __riscv_vredor_vs_i32m1_i32m1(vbits_acc, vzero32, vlmax);
    unsigned bits = (unsigned)__riscv_vmv_x_s_i32m1_i32(vbits) & 0x3FFu;

    for (int i = 0; i < 10; ++i) {
        used[i] = (int)((bits >> i) & 1u);
    }

    *sum_out = acc;
    return __builtin_popcount(bits);
}
