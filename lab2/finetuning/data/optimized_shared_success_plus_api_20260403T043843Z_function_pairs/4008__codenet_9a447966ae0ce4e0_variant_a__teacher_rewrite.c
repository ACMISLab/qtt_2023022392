/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4008
 * Dataset record id: teacher::codenet_9a447966ae0ce4e0_variant_a::grounded_direct_v1
 * sample_id: codenet_9a447966ae0ce4e0_variant_a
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
int split_accumulate_stride(const int *input,
                            int *bucket_hi,
                            int *bucket_lo,
                            int n,
                            int stride,
                            int threshold,
                            long long *sum_hi,
                            long long *sum_lo) {
    int hi_count = 0;
    int lo_count = 0;
    long long hi_total = 0;
    long long lo_total = 0;

    if (sum_hi) {
        *sum_hi = 0;
    }
    if (sum_lo) {
        *sum_lo = 0;
    }
    if (!input || !bucket_hi || !bucket_lo || n <= 0 || stride <= 0) {
        return 0;
    }

    for (int i = 0; i < n; ++i) {
        int v = *(input + i * stride);
        if (v >= threshold) {
            int adjusted = v - threshold;
            bucket_hi[hi_count++] = adjusted;
            hi_total += adjusted;
        } else {
            int adjusted = threshold - v;
            bucket_lo[lo_count++] = adjusted;
            lo_total += adjusted;
        }
    }

    for (int i = hi_count; i < n; ++i) {
        bucket_hi[i] = 0;
    }
    for (int i = lo_count; i < n; ++i) {
        bucket_lo[i] = 0;
    }

    if (sum_hi) {
        *sum_hi = hi_total;
    }
    if (sum_lo) {
        *sum_lo = lo_total;
    }

    return hi_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int split_accumulate_stride(const int *input, int *bucket_hi, int *bucket_lo, int n, int stride, int threshold, long long *sum_hi, long long *sum_lo)
{
    int hi_count = 0;
    int lo_count = 0;
    long long hi_total = 0;
    long long lo_total = 0;

    if (sum_hi) {
        *sum_hi = 0;
    }
    if (sum_lo) {
        *sum_lo = 0;
    }
    if (!input || !bucket_hi || !bucket_lo || n <= 0 || stride <= 0) {
        return 0;
    }

    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    const size_t vlmax64 = __riscv_vsetvlmax_e64m2();
    vint64m2_t acc_hi = __riscv_vmv_v_x_i64m2(0, vlmax64);
    vint64m2_t acc_lo = __riscv_vmv_v_x_i64m2(0, vlmax64);

    for (int i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        const int32_t *base = (const int32_t *)(input + (ptrdiff_t)i * (ptrdiff_t)stride);
        vint32m1_t v_in = __riscv_vlse32_v_i32m1(base, byte_stride, vl);

        vbool32_t m_hi = __riscv_vmsge_vx_i32m1_b32(v_in, threshold, vl);
        size_t k_hi = __riscv_vcpop_m_b32(m_hi, vl);
        size_t k_lo = vl - k_hi;
        vbool32_t m_lo = __riscv_vmnot_m_b32(m_hi, vl);

        const vint32m1_t v_hi = __riscv_vsub_vx_i32m1(v_in, threshold, vl);
        const vint32m1_t v_lo = __riscv_vrsub_vx_i32m1(v_in, threshold, vl);

        const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        const vint32m1_t hi_contrib = __riscv_vmerge_vvm_i32m1(vzero, v_hi, m_hi, vl);
        const vint32m1_t lo_contrib = __riscv_vmerge_vvm_i32m1(vzero, v_lo, m_lo, vl);

        acc_hi = __riscv_vadd_vv_i64m2(acc_hi, __riscv_vwadd_vx_i64m2(hi_contrib, 0, vl), vl);
        acc_lo = __riscv_vadd_vv_i64m2(acc_lo, __riscv_vwadd_vx_i64m2(lo_contrib, 0, vl), vl);

        if (k_hi) {
            const vint32m1_t packed = __riscv_vcompress_vm_i32m1(v_hi, m_hi, vl);
            __riscv_vse32_v_i32m1((int32_t *)(bucket_hi + hi_count), packed, k_hi);
            hi_count += (int)k_hi;
        }
        if (k_lo) {
            const vint32m1_t packed = __riscv_vcompress_vm_i32m1(v_lo, m_lo, vl);
            __riscv_vse32_v_i32m1((int32_t *)(bucket_lo + lo_count), packed, k_lo);
            lo_count += (int)k_lo;
        }

        i += (int)vl;
    }

    for (int i = hi_count; i < n;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1((int32_t *)(bucket_hi + i), vz, vl);
        i += (int)vl;
    }
    for (int i = lo_count; i < n;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1((int32_t *)(bucket_lo + i), vz, vl);
        i += (int)vl;
    }

    __riscv_vsetvl_e64m2(vlmax64);
    const vint64m1_t vzero64 = __riscv_vmv_v_x_i64m1(0, 1);
    hi_total = __riscv_vmv_x_s_i64m1_i64(__riscv_vredsum_vs_i64m2_i64m1(acc_hi, vzero64, vlmax64));
    lo_total = __riscv_vmv_x_s_i64m1_i64(__riscv_vredsum_vs_i64m2_i64m1(acc_lo, vzero64, vlmax64));

    if (sum_hi) {
        *sum_hi = hi_total;
    }
    if (sum_lo) {
        *sum_lo = lo_total;
    }

    return hi_count;
}
