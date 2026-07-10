/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6193
 * Dataset record id: teacher::codenet_a95bf1041fb2c2ad_variant_a::whitelist_strict_v1
 * sample_id: codenet_a95bf1041fb2c2ad_variant_a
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
int stride_conditional_bit_reduce(const unsigned int *src, int n, int stride, int threshold, int *dst, int dst_len)
{
    int i = 0;
    int k = 0;
    int total = 0;

    if (src == 0 || dst == 0 || n <= 0 || stride <= 0 || dst_len <= 0) {
        return 0;
    }

    while (i < n && k < dst_len) {
        unsigned int bit = *(src + i);
        int cnt = 0;

        while (bit != 0u) {
            cnt += (int)(bit & 1u);
            bit >>= 1;
        }

        if (cnt >= threshold) {
            *(dst + k) += cnt;
        } else {
            *(dst + k) -= (threshold - cnt);
        }

        total += *(dst + k);
        i += stride;
        k++;
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stride_conditional_bit_reduce(const unsigned int *src, int n, int stride, int threshold, int *dst, int dst_len)
{
    if (src == 0 || dst == 0 || n <= 0 || stride <= 0 || dst_len <= 0) {
        return 0;
    }

    {
        int max_from_n = ((n - 1) / stride) + 1;
        int count = (dst_len < max_from_n) ? dst_len : max_from_n;
        ptrdiff_t src_byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(unsigned int);
        if (count <= 0) {
            return 0;
        }

        size_t vl = __riscv_vsetvl_e32m1((size_t)count);
        vuint32m1_t vmask1 = __riscv_vmv_v_x_u32m1(0x55555555u, vl);
        vuint32m1_t vmask2 = __riscv_vmv_v_x_u32m1(0x33333333u, vl);
        vuint32m1_t vmask4 = __riscv_vmv_v_x_u32m1(0x0f0f0f0fu, vl);
        vuint32m1_t vmask6 = __riscv_vmv_v_x_u32m1(0x3fu, vl);
        vint32m1_t vthr = __riscv_vmv_v_x_i32m1(threshold, vl);
        vuint32m1_t vidx = __riscv_vid_v_u32m1(vl);

        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl);
        int k = 0;

        while (k < count) {
            int remaining = count - k;
            vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vidx, (uint32_t)remaining, vl);

            const unsigned int *src_k = src + (ptrdiff_t)k * (ptrdiff_t)stride;
            vuint32m1_t vx = __riscv_vlse32_v_u32m1_m(m, (const uint32_t *)src_k, src_byte_stride, vl);

            vuint32m1_t vtmp = __riscv_vsrl_vx_u32m1(vx, 1, vl);
            vtmp = __riscv_vand_vv_u32m1(vtmp, vmask1, vl);
            vx = __riscv_vsub_vv_u32m1(vx, vtmp, vl);

            vtmp = __riscv_vand_vv_u32m1(vx, vmask2, vl);
            vuint32m1_t vtmp2 = __riscv_vsrl_vx_u32m1(vx, 2, vl);
            vtmp2 = __riscv_vand_vv_u32m1(vtmp2, vmask2, vl);
            vx = __riscv_vadd_vv_u32m1(vtmp, vtmp2, vl);

            vtmp = __riscv_vsrl_vx_u32m1(vx, 4, vl);
            vx = __riscv_vadd_vv_u32m1(vx, vtmp, vl);
            vx = __riscv_vand_vv_u32m1(vx, vmask4, vl);

            vtmp = __riscv_vsrl_vx_u32m1(vx, 8, vl);
            vx = __riscv_vadd_vv_u32m1(vx, vtmp, vl);
            vtmp = __riscv_vsrl_vx_u32m1(vx, 16, vl);
            vx = __riscv_vadd_vv_u32m1(vx, vtmp, vl);
            vx = __riscv_vand_vv_u32m1(vx, vmask6, vl);

            vint32m1_t vcnt = __riscv_vreinterpret_v_u32m1_i32m1(vx);
            vint32m1_t vdst = __riscv_vle32_v_i32m1_m(m, (const int32_t *)(dst + k), vl);
            vint32m1_t vbase = __riscv_vadd_vv_i32m1(vdst, vcnt, vl);
            vint32m1_t vsubthr = __riscv_vsub_vv_i32m1(vbase, vthr, vl);
            vbool32_t mp = __riscv_vmsge_vx_i32m1_b32(vcnt, threshold, vl);
            vint32m1_t vout = __riscv_vmerge_vvm_i32m1(vsubthr, vbase, mp, vl);

            __riscv_vse32_v_i32m1_m(m, (int32_t *)(dst + k), vout, vl);
            vacc = __riscv_vadd_vv_i32m1_m(m, vacc, vout, vl);
            k += (int)vl;
        }

        vint32m1_t vtot = __riscv_vredsum_vs_i32m1_i32m1(vacc, __riscv_vmv_v_x_i32m1(0, vl), vl);
        return __riscv_vmv_x_s_i32m1_i32(vtot);
    }
}
