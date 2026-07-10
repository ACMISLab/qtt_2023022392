/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7088
 * Dataset record id: teacher::codenet_c9763637328b4877_variant_a::grounded_direct_v1
 * sample_id: codenet_c9763637328b4877_variant_a
 * split: val
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
long long refine_odd_stride_signal(int *arr, int n, int stride, int limit) {
    if (arr == 0 || n <= 0) {
        return 0;
    }

    if (stride <= 0) {
        stride = 1;
    }
    stride %= n;
    if (stride == 0) {
        stride = 1;
    }

    for (int i = 3; i < n; i += 2) {
        int prev = arr[i - 1];
        int prev2 = arr[i - 3];
        arr[i] = (prev >= prev2) ? 1 : 0;
    }

    for (int i = 3; i < n; i += 2) {
        int probe = (i + stride) % n;
        int mixed = arr[i - 1] + arr[probe];

        if (arr[i] != 0) {
            arr[i] = (mixed > limit) ? (mixed - limit) : (limit - mixed);
        } else if ((mixed & 1) != 0) {
            arr[i] = mixed;
        }
    }

    long long total = 0;
    for (int i = 0; i < n; i += stride) {
        int v = arr[i];

        if ((i & 1) == 0 && v < limit) {
            arr[i] = limit - v;
        } else if ((i & 1) != 0 && v > limit) {
            arr[i] = v - limit;
        }

        total += arr[i];
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long refine_odd_stride_signal(int *arr, int n, int stride, int limit)
{
    if (arr == 0 || n <= 0) {
        return 0;
    }

    if (stride <= 0) {
        stride = 1;
    }
    stride %= n;
    if (stride == 0) {
        stride = 1;
    }

    {
        int odd_count = (n - 2) / 2;
        ptrdiff_t odd_byte_stride = (ptrdiff_t)2 * (ptrdiff_t)sizeof(int);
        int t = 0;
        while (t < odd_count) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(odd_count - t));
            vint32m1_t vprev = __riscv_vlse32_v_i32m1(arr + 2 + (t * 2), odd_byte_stride, vl);
            vint32m1_t vprev2 = __riscv_vlse32_v_i32m1(arr + (t * 2), odd_byte_stride, vl);
            vbool32_t m = __riscv_vmsle_vv_i32m1_b32(vprev2, vprev, vl);
            vint32m1_t vzeros = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t vout = __riscv_vmerge_vxm_i32m1(vzeros, 1, m, vl);
            __riscv_vsse32_v_i32m1(arr + 3 + (t * 2), odd_byte_stride, vout, vl);
            t += (int)vl;
        }
    }

    for (int i = 3; i < n; i += 2) {
        int probe = (i + stride) % n;
        int mixed = arr[i - 1] + arr[probe];

        if (arr[i] != 0) {
            arr[i] = (mixed > limit) ? (mixed - limit) : (limit - mixed);
        } else if ((mixed & 1) != 0) {
            arr[i] = mixed;
        }
    }

    long long total = 0;
    {
        int trip_count = ((n - 1) / stride) + 1;
        ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)trip_count);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t vlimit = __riscv_vmv_v_x_i32m1(limit, vlmax);
        vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);

        vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

        int t = 0;
        int stride_is_odd = stride & 1;
        while (t < trip_count) {
            size_t remaining = (size_t)(trip_count - t);
            vbool32_t mactive = __riscv_vmsltu_vx_u32m1_b32(vid, remaining, vlmax);

            int base_idx = t * stride;
            vint32m1_t vvals = __riscv_vlse32_v_i32m1_m(mactive, arr + base_idx, byte_stride, vlmax);
            vvals = __riscv_vmerge_vvm_i32m1(vzero, vvals, mactive, vlmax);

            vbool32_t meven;
            vbool32_t modd;
            if (stride_is_odd) {
                vuint32m1_t vt = __riscv_vadd_vx_u32m1(vid, (uint32_t)t, vlmax);
                vuint32m1_t parity = __riscv_vand_vx_u32m1(vt, 1u, vlmax);
                meven = __riscv_vmseq_vx_u32m1_b32(parity, 0u, vlmax);
                modd = __riscv_vmsne_vx_u32m1_b32(parity, 0u, vlmax);
            } else {
                meven = mactive;
                modd = __riscv_vmsne_vv_u32m1_b32(vid, vid, vlmax);
            }

            vbool32_t m_lt = __riscv_vmslt_vx_i32m1_b32(vvals, limit, vlmax);
            vbool32_t m_gt = __riscv_vmsgt_vx_i32m1_b32(vvals, limit, vlmax);

            vbool32_t m_even_lt = __riscv_vmand_mm_b32(mactive, __riscv_vmand_mm_b32(meven, m_lt, vlmax), vlmax);
            vbool32_t m_odd_gt = __riscv_vmand_mm_b32(mactive, __riscv_vmand_mm_b32(modd, m_gt, vlmax), vlmax);

            vint32m1_t vsub_l = __riscv_vsub_vv_i32m1(vlimit, vvals, vlmax);
            vint32m1_t vsub_r = __riscv_vsub_vv_i32m1(vvals, vlimit, vlmax);

            vint32m1_t vout = vvals;
            vout = __riscv_vmerge_vvm_i32m1(vout, vsub_l, m_even_lt, vlmax);
            vout = __riscv_vmerge_vvm_i32m1(vout, vsub_r, m_odd_gt, vlmax);

            __riscv_vsse32_v_i32m1_m(mactive, arr + base_idx, byte_stride, vout, vlmax);
            vacc = __riscv_vwadd_wv_i64m2(vacc, vout, vlmax);

            t += (int)vlmax;
        }

        vint64m1_t vtot = __riscv_vredsum_vs_i64m2_i64m1(vacc, __riscv_vmv_v_x_i64m1(0, 1), vlmax);
        total = (long long)__riscv_vmv_x_s_i64m1_i64(vtot);
    }

    return total;
}
