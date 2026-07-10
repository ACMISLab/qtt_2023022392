/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5710
 * Dataset record id: teacher::codenet_e96e79757efe4dbf_variant_a::grounded_direct_v1
 * sample_id: codenet_e96e79757efe4dbf_variant_a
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
int build_strided_quad_sum_histogram(const int *arr, int n, int stride, int *mp, int mp_len)
{
    if (arr == 0 || mp == 0 || n <= 0 || stride <= 0 || mp_len <= 0) {
        return 0;
    }

    for (int i = 0; i < mp_len; ++i) {
        mp[i] = 0;
    }

    int count = 0;
    for (int i = 0; i + 3 * stride < n; ++i) {
        int s = arr[i] + arr[i + stride] + arr[i + 2 * stride] + arr[i + 3 * stride];
        int idx;

        if (s < 0) {
            idx = 0;
        } else if (s >= mp_len) {
            idx = mp_len - 1;
        } else {
            idx = s;
        }

        if (((arr[i] ^ arr[i + 3 * stride]) & 1) != 0) {
            mp[idx] += 2;
        } else {
            mp[idx] += 1;
        }
        count++;
    }

    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_strided_quad_sum_histogram(const int *arr, int n, int stride, int *mp, int mp_len)
{
    if (arr == 0 || mp == 0 || n <= 0 || stride <= 0 || mp_len <= 0) {
        return 0;
    }

    for (int i = 0; i < mp_len; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(mp_len - i));
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1((int32_t *)(mp + i), vzero, vl);
        i += (int)vl;
    }

    long long three_stride_ll = (long long)stride * 3LL;
    if (three_stride_ll >= (long long)n) {
        return 0;
    }

    int limit = n - (int)three_stride_ll;
    int idx_max = mp_len - 1;

    for (int i = 0; i < limit; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(limit - i));

        const int32_t *p0 = (const int32_t *)(arr + i);
        const int32_t *p1 = (const int32_t *)(arr + i + stride);
        const int32_t *p2 = (const int32_t *)(arr + i + 2 * stride);
        const int32_t *p3 = (const int32_t *)(arr + i + 3 * stride);

        vint32m1_t v0 = __riscv_vle32_v_i32m1(p0, vl);
        vint32m1_t v1 = __riscv_vle32_v_i32m1(p1, vl);
        vint32m1_t v2 = __riscv_vle32_v_i32m1(p2, vl);
        vint32m1_t v3 = __riscv_vle32_v_i32m1(p3, vl);

        vint32m1_t s01 = __riscv_vadd_vv_i32m1(v0, v1, vl);
        vint32m1_t s23 = __riscv_vadd_vv_i32m1(v2, v3, vl);
        vint32m1_t vsum = __riscv_vadd_vv_i32m1(s01, s23, vl);

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vidx = __riscv_vmax_vx_i32m1(vsum, 0, vl);
        vidx = __riscv_vmin_vx_i32m1(vidx, idx_max, vl);

        vint32m1_t vx = __riscv_vxor_vv_i32m1(v0, v3, vl);
        vint32m1_t vodd = __riscv_vand_vx_i32m1(vx, 1, vl);
        vbool32_t modd = __riscv_vmsne_vx_i32m1_b32(vodd, 0, vl);
        vint32m1_t vinc = __riscv_vmerge_vxm_i32m1(__riscv_vmv_v_x_i32m1(1, vl), 2, modd, vl);

        vint32m1_t vprefix = vinc;
        vint32m1_t vfill_neg1 = __riscv_vmv_v_x_i32m1(-1, vl);
        for (size_t sh = 1; sh < vl; ++sh) {
            vint32m1_t vidx_sh = __riscv_vslideup_vx_i32m1(vfill_neg1, vidx, sh, vl);
            vint32m1_t vinc_sh = __riscv_vslideup_vx_i32m1(vzero, vinc, sh, vl);
            vbool32_t meq = __riscv_vmseq_vv_i32m1_b32(vidx, vidx_sh, vl);
            vint32m1_t vadd = __riscv_vmerge_vvm_i32m1(vzero, vinc_sh, meq, vl);
            vprefix = __riscv_vadd_vv_i32m1(vprefix, vadd, vl);
        }

        vuint32m1_t vidx_u = __riscv_vreinterpret_v_i32m1_u32m1(vidx);
        vuint32m1_t voff = __riscv_vsll_vx_u32m1(vidx_u, 2, vl);

        vint32m1_t vold = __riscv_vloxei32_v_i32m1((const int32_t *)mp, voff, vl);
        vint32m1_t vnew = __riscv_vadd_vv_i32m1(vold, vprefix, vl);
        __riscv_vsoxei32_v_i32m1((int32_t *)mp, voff, vnew, vl);

        i += (int)vl;
    }

    return limit;
}
