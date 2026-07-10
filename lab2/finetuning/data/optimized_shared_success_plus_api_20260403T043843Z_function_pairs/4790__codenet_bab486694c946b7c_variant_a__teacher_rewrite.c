/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4790
 * Dataset record id: teacher::codenet_bab486694c946b7c_variant_a::grounded_direct_v1
 * sample_id: codenet_bab486694c946b7c_variant_a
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
int prefix_count_strided_threshold(const int *data, int n, int stride, int threshold, int *prefix_count, long long *selected_sum) {
    if (!data || !prefix_count || n <= 0) {
        if (selected_sum) {
            *selected_sum = 0;
        }
        return 0;
    }

    if (stride <= 0) {
        stride = 1;
    }

    int count = 0;
    long long sum = 0;

    for (int i = 0; i < n; ++i) {
        int v = data[i * stride];
        if (v >= threshold) {
            ++count;
            sum += (long long)v;
        } else if (v <= -threshold) {
            sum -= (long long)v;
        }
        prefix_count[i] = count;
    }

    if (selected_sum) {
        *selected_sum = sum;
    }

    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int prefix_count_strided_threshold(const int *data, int n, int stride, int threshold, int *prefix_count, long long *selected_sum)
{
    if (!data || !prefix_count || n <= 0) {
        if (selected_sum) {
            *selected_sum = 0;
        }
        return 0;
    }

    if (stride <= 0) {
        stride = 1;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    int count = 0;
    int i = 0;

    const int neg_threshold = -threshold;

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    const vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);

    vint64m2_t vsum64 = __riscv_vmv_v_x_i64m2(0, vlmax);

    for (; i + (int)vlmax <= n; i += (int)vlmax) {
        const int *base = data + (ptrdiff_t)i * (ptrdiff_t)stride;
        vint32m1_t v = __riscv_vlse32_v_i32m1(base, byte_stride, vlmax);

        vbool32_t mpos = __riscv_vmsge_vx_i32m1_b32(v, threshold, vlmax);
        vbool32_t mlt = __riscv_vmslt_vx_i32m1_b32(v, threshold, vlmax);
        vbool32_t mneg_raw = __riscv_vmsle_vx_i32m1_b32(v, neg_threshold, vlmax);
        vbool32_t mneg = __riscv_vmand_mm_b32(mlt, mneg_raw, vlmax);

        vint64m2_t v64 = __riscv_vwcvt_x_x_v_i64m2(v, vlmax);
        vsum64 = __riscv_vadd_vv_i64m2_m(mpos, vsum64, v64, vlmax);
        vsum64 = __riscv_vsub_vv_i64m2_m(mneg, vsum64, v64, vlmax);

        vuint32m1_t v_excl = __riscv_viota_m_u32m1(mpos, vlmax);
        vuint32m1_t v_inc = __riscv_vmerge_vxm_u32m1(__riscv_vmv_v_x_u32m1(0, vlmax), 1u, mpos, vlmax);
        vuint32m1_t v_pref = __riscv_vadd_vv_u32m1(v_excl, v_inc, vlmax);
        v_pref = __riscv_vadd_vx_u32m1(v_pref, (uint32_t)count, vlmax);
        __riscv_vse32_v_u32m1((uint32_t *)(prefix_count + i), v_pref, vlmax);

        count = prefix_count[i + (int)vlmax - 1];
    }

    const int rem = n - i;
    if (rem > 0) {
        vbool32_t mrem = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)rem, vlmax);

        const int *base = data + (ptrdiff_t)i * (ptrdiff_t)stride;
        vint32m1_t vfull = __riscv_vlse32_v_i32m1_m(mrem, base, byte_stride, vlmax);

        vbool32_t mpos_full = __riscv_vmsge_vx_i32m1_b32(vfull, threshold, vlmax);
        vbool32_t mlt_full = __riscv_vmslt_vx_i32m1_b32(vfull, threshold, vlmax);
        vbool32_t mneg_raw_full = __riscv_vmsle_vx_i32m1_b32(vfull, neg_threshold, vlmax);
        vbool32_t mneg_full = __riscv_vmand_mm_b32(mlt_full, mneg_raw_full, vlmax);
        mpos_full = __riscv_vmand_mm_b32(mpos_full, mrem, vlmax);
        mneg_full = __riscv_vmand_mm_b32(mneg_full, mrem, vlmax);

        vint64m2_t v64 = __riscv_vwcvt_x_x_v_i64m2(vfull, vlmax);
        vsum64 = __riscv_vadd_vv_i64m2_m(mpos_full, vsum64, v64, vlmax);
        vsum64 = __riscv_vsub_vv_i64m2_m(mneg_full, vsum64, v64, vlmax);

        size_t vl = __riscv_vsetvl_e32m1((size_t)rem);
        vint32m1_t v = __riscv_vlse32_v_i32m1(base, byte_stride, vl);
        vbool32_t mpos = __riscv_vmsge_vx_i32m1_b32(v, threshold, vl);

        vuint32m1_t v_excl = __riscv_viota_m_u32m1(mpos, vl);
        vuint32m1_t v_inc = __riscv_vmerge_vxm_u32m1(__riscv_vmv_v_x_u32m1(0, vl), 1u, mpos, vl);
        vuint32m1_t v_pref = __riscv_vadd_vv_u32m1(v_excl, v_inc, vl);
        v_pref = __riscv_vadd_vx_u32m1(v_pref, (uint32_t)count, vl);
        __riscv_vse32_v_u32m1((uint32_t *)(prefix_count + i), v_pref, vl);

        count = prefix_count[n - 1];
    }

    long long sum = 0;
    {
        vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, (size_t)1);
        vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vsum64, vzero, vlmax);
        int64_t tmp[1];
        __riscv_vse64_v_i64m1(tmp, vred, (size_t)1);
        sum = (long long)tmp[0];
    }

    if (selected_sum) {
        *selected_sum = sum;
    }

    return count;
}
