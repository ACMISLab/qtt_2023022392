/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0339
 * Dataset record id: teacher::codenet_03e2cdeff397e7d7_variant_a::grounded_direct_v1
 * sample_id: codenet_03e2cdeff397e7d7_variant_a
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
unsigned long long gather_threshold_crossings(const int *arr,
                                              unsigned long long n,
                                              unsigned long long stride,
                                              int threshold,
                                              unsigned long long *hit_index,
                                              long long *score) {
    unsigned long long count = 0;
    long long acc = 0;

    if (stride == 0) {
        *score = 0;
        return 0;
    }

    for (unsigned long long i = 1; i < n; ++i) {
        const int *prev_ptr = arr + (i - 1) * stride;
        const int *curr_ptr = arr + i * stride;
        int prev = *prev_ptr;
        int curr = *curr_ptr;

        if (prev < threshold && curr >= threshold) {
            hit_index[count++] = i;
            acc += (long long)(curr - threshold);
        } else if (curr < threshold) {
            acc -= (long long)(threshold - curr);
        }
    }

    *score = acc;
    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
unsigned long long gather_threshold_crossings(const int *arr, unsigned long long n, unsigned long long stride, int threshold, unsigned long long *hit_index, long long *score)
{
    unsigned long long count = 0;
    long long acc = 0;

    if (stride == 0) {
        *score = 0;
        return 0;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    vint64m1_t vzero64_init = __riscv_vmv_v_x_i64m1(0, 1);

    unsigned long long i = 1;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        const int32_t *prev_base = (const int32_t *)(arr + (i - 1) * stride);
        const int32_t *curr_base = (const int32_t *)(arr + i * stride);
        vint32m1_t vprev = __riscv_vlse32_v_i32m1(prev_base, byte_stride, vl);
        vint32m1_t vcurr = __riscv_vlse32_v_i32m1(curr_base, byte_stride, vl);

        vbool32_t prev_lt = __riscv_vmslt_vx_i32m1_b32(vprev, threshold, vl);
        vbool32_t curr_lt = __riscv_vmslt_vx_i32m1_b32(vcurr, threshold, vl);
        vbool32_t curr_ge = __riscv_vmnot_m_b32(curr_lt, vl);
        vbool32_t crossed = __riscv_vmand_mm_b32(prev_lt, curr_ge, vl);
        vbool32_t contrib_m = __riscv_vmor_mm_b32(curr_lt, crossed, vl);

        vint32m1_t vdelta = __riscv_vsub_vx_i32m1(vcurr, threshold, vl);
        vint32m1_t vsel = __riscv_vmerge_vxm_i32m1(vdelta, 0, contrib_m, vl);

        vint64m1_t vsum = __riscv_vwredsum_vs_i32m1_i64m1(vsel, vzero64_init, vl);
        int64_t partial;
        __riscv_vse64_v_i64m1(&partial, vsum, 1);
        acc += (long long)partial;

        size_t hits = (size_t)__riscv_vcpop_m_b32(crossed, vl);
        if (hits != 0) {
            for (size_t lane = 0; lane < vl; ++lane) {
                unsigned long long idx = i + (unsigned long long)lane;
                int prev = arr[(idx - 1) * stride];
                int curr = arr[idx * stride];
                if (prev < threshold && curr >= threshold) {
                    hit_index[count++] = idx;
                }
            }
        }

        i += (unsigned long long)vl;
    }

    *score = acc;
    return count;
}
