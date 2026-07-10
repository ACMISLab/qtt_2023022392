/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0480
 * Dataset record id: teacher::codenet_0dc9df9b0216e556_variant_a::grounded_direct_v1
 * sample_id: codenet_0dc9df9b0216e556_variant_a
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
long long accumulate_stride_updates(const int *src, int *dst, int n, int d) {
    if (src == 0 || dst == 0 || d <= 0 || n <= d) {
        return 0;
    }

    int i = 1;
    int y = d * d;
    long long sum = 0;

    while (d * i <= n - d) {
        int idx = d * i;
        int left = src[idx - d];
        int cur = src[idx];
        int candidate = y + cur * cur + left;

        if (candidate > dst[idx]) {
            dst[idx] = candidate;
        } else {
            dst[idx] -= (left & 3);
        }

        sum += dst[idx];
        i++;
        y = (d * i) * (d * i);
    }

    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long accumulate_stride_updates(const int *src, int *dst, int n, int d)
{
    if (src == 0 || dst == 0 || d <= 0 || n <= d) {
        return 0;
    }

    int count = (n - d) / d;
    if (count <= 0) return 0;

    ptrdiff_t stride_bytes = (ptrdiff_t)d * (ptrdiff_t)sizeof(int);

    size_t vlmax = __riscv_vsetvl_e64m2((size_t)-1);
    vint64m2_t vsum = __riscv_vmv_v_x_i64m2(0, vlmax);

    int pos = 0;
    while (pos < count) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - pos));

        const int *left_ptr = src + pos * d;
        const int *cur_ptr = src + (pos + 1) * d;
        int *dst_ptr = dst + (pos + 1) * d;

        vint32m1_t vleft = __riscv_vlse32_v_i32m1(left_ptr, stride_bytes, vl);
        vint32m1_t vcur = __riscv_vlse32_v_i32m1(cur_ptr, stride_bytes, vl);
        vint32m1_t vdst = __riscv_vlse32_v_i32m1(dst_ptr, stride_bytes, vl);

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vint32m1_t vi = __riscv_vadd_vx_i32m1(__riscv_vreinterpret_v_u32m1_i32m1(vid), pos + 1, vl);
        vint32m1_t vidx = __riscv_vmul_vx_i32m1(vi, d, vl);
        vint32m1_t vy = __riscv_vmul_vv_i32m1(vidx, vidx, vl);

        vint32m1_t vcur2 = __riscv_vmul_vv_i32m1(vcur, vcur, vl);
        vint32m1_t vcand = __riscv_vadd_vv_i32m1(vy, vcur2, vl);
        vcand = __riscv_vadd_vv_i32m1(vcand, vleft, vl);

        vbool32_t m_better = __riscv_vmsgt_vv_i32m1_b32(vcand, vdst, vl);
        vint32m1_t vleft3 = __riscv_vand_vx_i32m1(vleft, 3, vl);
        vint32m1_t velse = __riscv_vsub_vv_i32m1(vdst, vleft3, vl);
        vint32m1_t vnew = __riscv_vmerge_vvm_i32m1(velse, vcand, m_better, vl);

        __riscv_vsse32_v_i32m1(dst_ptr, stride_bytes, vnew, vl);

        vint64m2_t vnew64 = __riscv_vsext_vf2_i64m2(vnew, vl);
        vsum = __riscv_vadd_vv_i64m2(vsum, vnew64, vl);

        pos += (int)vl;
    }

    size_t vl1 = __riscv_vsetvl_e64m1(1);
    vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vl1);
    vint64m1_t vreduced = __riscv_vredsum_vs_i64m2_i64m1(vsum, vzero, vlmax);
    int64_t sum64 = 0;
    __riscv_vse64_v_i64m1(&sum64, vreduced, vl1);
    return (long long)sum64;
}
