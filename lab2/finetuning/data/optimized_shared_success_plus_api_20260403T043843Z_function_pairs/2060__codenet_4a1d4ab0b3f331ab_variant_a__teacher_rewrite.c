/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2060
 * Dataset record id: teacher::codenet_4a1d4ab0b3f331ab_variant_a::grounded_direct_v1
 * sample_id: codenet_4a1d4ab0b3f331ab_variant_a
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
long long accumulate_stride_frontier(const int *arr, int n, int seed_step, int *masked)
{
    if (arr == 0 || masked == 0 || n <= 0) {
        return 0;
    }
    if (seed_step < 1) {
        seed_step = 1;
    }

    for (int i = 0; i < n; ++i) {
        masked[i] = 0;
    }

    long long score = 0;
    for (int i = 0; i < n; ++i) {
        if (masked[i] != 0) {
            continue;
        }

        int frontier = arr[i];
        score += frontier;

        int stride = (i % seed_step) + 1;
        for (int j = i + stride; j < n; j += stride) {
            int v = arr[j];
            if (v <= frontier) {
                masked[j] = 1;
            } else {
                frontier = v;
                score += frontier;
            }
        }
    }

    return score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long accumulate_stride_frontier(const int *arr, int n, int seed_step, int *masked)
{
    if (arr == 0 || masked == 0 || n <= 0) {
        return 0;
    }
    if (seed_step < 1) {
        seed_step = 1;
    }

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1((int32_t *)(masked + i), vzero, vl);
        i += (int)vl;
    }

    const int32_t neg_inf = (int32_t)0x80000000u;
    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);

    long long score = 0;
    for (int i = 0; i < n; ++i) {
        if (masked[i] != 0) {
            continue;
        }

        int32_t frontier = (int32_t)arr[i];
        score += (long long)frontier;

        int stride = (i % seed_step) + 1;
        ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int32_t);
        vint64m2_t vscore_acc = __riscv_vmv_v_x_i64m2((int64_t)0, vlmax);

        for (int j = i + stride; j < n; ) {
            size_t remaining = (size_t)(((n - 1 - j) / stride) + 1);
            size_t vl = __riscv_vsetvl_e32m1(remaining);

            vint32m1_t vvals = __riscv_vlse32_v_i32m1((const int32_t *)(arr + j), byte_stride, vl);
            vint32m1_t vm_old = __riscv_vlse32_v_i32m1((const int32_t *)(masked + j), byte_stride, vl);

            vint32m1_t pref = vvals;
            vint32m1_t vfill = __riscv_vmv_v_x_i32m1(neg_inf, vl);
            for (size_t shift = 1; shift < vl; shift <<= 1) {
                vint32m1_t shifted = __riscv_vslideup_vx_i32m1(vfill, pref, shift, vl);
                pref = __riscv_vmax_vv_i32m1(pref, shifted, vl);
            }

            vint32m1_t excl = __riscv_vslideup_vx_i32m1(vfill, pref, (size_t)1, vl);
            vint32m1_t vfrontier = __riscv_vmv_v_x_i32m1(frontier, vl);
            vint32m1_t thresh = __riscv_vmax_vv_i32m1(excl, vfrontier, vl);

            vbool32_t m_rec = __riscv_vmslt_vv_i32m1_b32(thresh, vvals, vl);
            vbool32_t m_non = __riscv_vmnot_m_b32(m_rec, vl);

            vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
            vint32m1_t vm_new = __riscv_vmerge_vvm_i32m1(vm_old, vone, m_non, vl);
            __riscv_vsse32_v_i32m1((int32_t *)(masked + j), byte_stride, vm_new, vl);

            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t vrec32 = __riscv_vmerge_vvm_i32m1(vzero, vvals, m_rec, vl);
            vint64m2_t vrec64 = __riscv_vwadd_vx_i64m2(vrec32, 0, vl);
            vscore_acc = __riscv_vadd_vv_i64m2(vscore_acc, vrec64, vl);

            vint32m1_t last = __riscv_vslidedown_vx_i32m1(pref, (size_t)(vl - 1), vl);
            int32_t chunk_max = __riscv_vmv_x_s_i32m1_i32(last);
            if (chunk_max > frontier) frontier = chunk_max;

            j += (int)(vl * (size_t)stride);
        }

        vint64m1_t z = __riscv_vmv_v_x_i64m1((int64_t)0, (size_t)1);
        vint64m1_t r = __riscv_vredsum_vs_i64m2_i64m1(vscore_acc, z, vlmax);
        int64_t partial;
        __riscv_vse64_v_i64m1(&partial, r, (size_t)1);
        score += (long long)partial;
    }

    return score;
}
