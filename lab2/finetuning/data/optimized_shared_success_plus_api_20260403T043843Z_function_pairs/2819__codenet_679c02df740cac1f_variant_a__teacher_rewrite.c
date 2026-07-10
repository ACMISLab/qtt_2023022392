/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2819
 * Dataset record id: teacher::codenet_679c02df740cac1f_variant_a::grounded_direct_v1
 * sample_id: codenet_679c02df740cac1f_variant_a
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
int reduce_stride_gcd_filter(const int *src, int *dst, int n, int stride, int seed)
{
    if (src == 0 || dst == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int i = 0;
    int out_count = 0;
    int score = 0;

    while (i < n) {
        int v = *(src + i);
        long long x = v;
        long long y = (long long)seed + i;

        if (x < 0) {
            x = -x;
        }
        if (y < 0) {
            y = -y;
        }

        if (x < y) {
            long long t = x;
            x = y;
            y = t;
        }

        while (y > 0) {
            long long r = x % y;
            x = y;
            y = r;
        }

        if (x > 1) {
            int adjust = (int)(x % 23);
            *(dst + out_count) = v - adjust;
            score += adjust;
            out_count++;
        } else if (((i / stride) & 1) == 0) {
            *(dst + out_count) = v + seed;
            out_count++;
        } else if (v > seed) {
            score += v - seed;
        }

        i += stride;
    }

    return score + out_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reduce_stride_gcd_filter(const int *src, int *dst, int n, int stride, int seed)
{
    if (src == 0 || dst == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    const int count = (n + stride - 1) / stride;
    if (count <= 0) {
        return 0;
    }

    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int32_t);

    const size_t vlmax = __riscv_vsetvlmax_e32m1();
    const vuint32m1_t vid_u = __riscv_vid_v_u32m1(vlmax);
    const vint32m1_t vid_i = __riscv_vreinterpret_v_u32m1_i32m1(vid_u);

    const vint32m1_t vzero32 = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint64m2_t vscore = __riscv_vmv_v_x_i64m2(0, vlmax);

    int out_count = 0;

    for (int step = 0; step < count; step += (int)vlmax) {
        const size_t rem = (size_t)(count - step);
        const size_t chunk = rem < vlmax ? rem : vlmax;
        const vbool32_t mactive = __riscv_vmsltu_vx_u32m1_b32(vid_u, (uint32_t)chunk, vlmax);

        const int32_t *base = (const int32_t *)(src + (ptrdiff_t)step * (ptrdiff_t)stride);
        vint32m1_t v = __riscv_vlse32_v_i32m1_m(mactive, base, byte_stride, vlmax);
        v = __riscv_vmerge_vvm_i32m1(vzero32, v, mactive, vlmax);

        const vint32m1_t vk = __riscv_vadd_vx_i32m1(vid_i, step, vlmax);
        const vint32m1_t vi = __riscv_vmul_vx_i32m1(vk, stride, vlmax);

        vint64m2_t vx = __riscv_vwadd_vx_i64m2(v, 0, vlmax);
        vint64m2_t vy = __riscv_vwadd_vx_i64m2(vi, seed, vlmax);
        const vint64m2_t vzero64 = __riscv_vmv_v_x_i64m2(0, vlmax);
        const vbool32_t mxneg = __riscv_vmslt_vx_i64m2_b32(vx, 0, vlmax);
        const vbool32_t myneg = __riscv_vmslt_vx_i64m2_b32(vy, 0, vlmax);
        const vint64m2_t vxneg = __riscv_vsub_vv_i64m2(vzero64, vx, vlmax);
        const vint64m2_t vyneg = __riscv_vsub_vv_i64m2(vzero64, vy, vlmax);
        vx = __riscv_vmerge_vvm_i64m2(vx, vxneg, mxneg, vlmax);
        vy = __riscv_vmerge_vvm_i64m2(vy, vyneg, myneg, vlmax);

        vbool32_t my = __riscv_vmsne_vx_i64m2_b32(vy, 0, vlmax);
        while (__riscv_vcpop_m_b32(my, vlmax) != 0) {
            const vint64m2_t r = __riscv_vrem_vv_i64m2_m(my, vx, vy, vlmax);
            vx = __riscv_vmerge_vvm_i64m2(vx, vy, my, vlmax);
            vy = __riscv_vmerge_vvm_i64m2(vy, r, my, vlmax);
            my = __riscv_vmsne_vx_i64m2_b32(vy, 0, vlmax);
        }

        const vbool32_t mgcd_gt1 = __riscv_vmand_mm_b32(__riscv_vmsgt_vx_i64m2_b32(vx, 1, vlmax), mactive, vlmax);
        const vbool32_t mnot_gcd = __riscv_vmand_mm_b32(mactive, __riscv_vmnot_m_b32(mgcd_gt1, vlmax), vlmax);

        const vint64m2_t vadj64 = __riscv_vrem_vx_i64m2(vx, 23, vlmax);
        const vint32m1_t vadj = __riscv_vnclip_wx_i32m1(vadj64, 0, 0, vlmax);

        const vint32m1_t v_out_mul = __riscv_vsub_vv_i32m1(v, vadj, vlmax);
        const vint32m1_t v_out_add = __riscv_vadd_vx_i32m1(v, seed, vlmax);

        const vbool32_t mk_even = __riscv_vmand_mm_b32(mactive, __riscv_vmseq_vx_i32m1_b32(__riscv_vand_vx_i32m1(vk, 1, vlmax), 0, vlmax), vlmax);
        const vbool32_t mout2 = __riscv_vmand_mm_b32(mnot_gcd, mk_even, vlmax);
        const vbool32_t mout = __riscv_vmor_mm_b32(mgcd_gt1, mout2, vlmax);

        vint32m1_t vout = __riscv_vmerge_vvm_i32m1(v_out_add, v_out_mul, mgcd_gt1, vlmax);
        const size_t kept = __riscv_vcpop_m_b32(mout, vlmax);
        if (kept) {
            const vint32m1_t packed = __riscv_vcompress_vm_i32m1(vout, mout, vlmax);
            __riscv_vse32_v_i32m1((int32_t *)(dst + out_count), packed, kept);
            out_count += (int)kept;
        }

        const vbool32_t mk_odd = __riscv_vmand_mm_b32(mnot_gcd, __riscv_vmnot_m_b32(mk_even, vlmax), vlmax);
        const vbool32_t mv_gt_seed = __riscv_vmand_mm_b32(mactive, __riscv_vmsgt_vx_i32m1_b32(v, seed, vlmax), vlmax);
        const vbool32_t mthird = __riscv_vmand_mm_b32(mk_odd, mv_gt_seed, vlmax);

        const vint32m1_t sc1 = __riscv_vmerge_vvm_i32m1(vzero32, vadj, mgcd_gt1, vlmax);
        const vint32m1_t diff = __riscv_vsub_vx_i32m1(v, seed, vlmax);
        const vint32m1_t sc2 = __riscv_vmerge_vvm_i32m1(vzero32, diff, mthird, vlmax);
        const vint32m1_t sc = __riscv_vadd_vv_i32m1(sc1, sc2, vlmax);
        vscore = __riscv_vadd_vv_i64m2(vscore, __riscv_vwadd_vx_i64m2(sc, 0, vlmax), vlmax);
    }

    vint64m1_t vzero64 = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vscore, vzero64, vlmax);
    int64_t score64 = 0;
    __riscv_vse64_v_i64m1(&score64, vred, 1);

    return (int)(score64 + (int64_t)out_count);
}
