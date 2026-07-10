/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1898
 * Dataset record id: teacher::codenet_442c3c5bf25aa7ca_variant_a::grounded_direct_v1
 * sample_id: codenet_442c3c5bf25aa7ca_variant_a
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
int stride_align_reduce(int *data, int n, int stride, int a, int b) {
    if (data == 0 || n <= 0 || stride <= 0 || a <= 0 || b <= 0) {
        return 0;
    }

    int i = 0;
    int reduced = 0;
    while (i < n) {
        long long A = (long long)(data[i] >= 0 ? data[i] : -data[i]) + a;
        long long B = (long long)(i + 1) * b;

        while (A != B) {
            if (A > B) {
                B = ((A + b - 1) / b) * b;
            } else {
                A = ((B + a - 1) / a) * a;
            }
        }

        if ((data[i] & 1) == 0) {
            data[i] += (int)(A / a);
        } else {
            data[i] -= (int)(B / b);
        }

        reduced += data[i];
        i += stride;
    }

    return reduced;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stride_align_reduce(int *data, int n, int stride, int a, int b)
{
    if (data == 0 || n <= 0 || stride <= 0 || a <= 0 || b <= 0) {
        return 0;
    }

    const int count = (n + stride - 1) / stride;
    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    unsigned int ua = (unsigned int)a;
    unsigned int ub = (unsigned int)b;
    unsigned int g = ua;
    unsigned int t = ub;
    while (t != 0u) {
        unsigned int r = g % t;
        g = t;
        t = r;
    }

    const uint64_t lcm = (uint64_t)(ua / g) * (uint64_t)ub;
    const uint64_t lcm_m1 = lcm - 1ULL;
    const uint64_t factor_a = lcm / (uint64_t)ua;
    const uint64_t factor_b = lcm / (uint64_t)ub;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

    for (int j = 0; j < count; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - j));
        int *base = data + (ptrdiff_t)j * (ptrdiff_t)stride;

        vint32m1_t v = __riscv_vlse32_v_i32m1(base, byte_stride, vl);

        vint64m2_t v64 = __riscv_vwadd_vx_i64m2(v, 0, vl);
        vbool32_t mneg = __riscv_vmslt_vx_i64m2_b32(v64, 0, vl);
        vint64m2_t vneg = __riscv_vneg_v_i64m2(v64, vl);
        vint64m2_t vabs_s = __riscv_vmerge_vvm_i64m2(v64, vneg, mneg, vl);
        vuint64m2_t vabs = __riscv_vreinterpret_v_i64m2_u64m2(vabs_s);
        vuint64m2_t vA = __riscv_vadd_vx_u64m2(vabs, (uint64_t)ua, vl);

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vj = __riscv_vadd_vx_u32m1(vid, (uint32_t)j, vl);
        vuint32m1_t vidx = __riscv_vmul_vx_u32m1(vj, (uint32_t)stride, vl);
        vuint32m1_t vidx1 = __riscv_vadd_vx_u32m1(vidx, 1u, vl);
        vuint64m2_t vidx1_64 = __riscv_vwaddu_vx_u64m2(vidx1, 0u, vl);
        vuint64m2_t vB = __riscv_vmul_vx_u64m2(vidx1_64, (uint64_t)ub, vl);

        vuint64m2_t vmax = __riscv_vmaxu_vv_u64m2(vA, vB, vl);
        vuint64m2_t vtmp = __riscv_vadd_vx_u64m2(vmax, lcm_m1, vl);
        vuint64m2_t vq = __riscv_vdivu_vx_u64m2(vtmp, lcm, vl);

        vuint64m2_t vda64 = __riscv_vmul_vx_u64m2(vq, factor_a, vl);
        vuint64m2_t vdb64 = __riscv_vmul_vx_u64m2(vq, factor_b, vl);
        vuint32m1_t vda32u = __riscv_vnsrl_wx_u32m1(vda64, 0, vl);
        vuint32m1_t vdb32u = __riscv_vnsrl_wx_u32m1(vdb64, 0, vl);
        vint32m1_t vda32 = __riscv_vreinterpret_v_u32m1_i32m1(vda32u);
        vint32m1_t vdb32 = __riscv_vreinterpret_v_u32m1_i32m1(vdb32u);

        vint32m1_t veven = __riscv_vadd_vv_i32m1(v, vda32, vl);
        vint32m1_t vodd = __riscv_vsub_vv_i32m1(v, vdb32, vl);

        vint32m1_t lsb = __riscv_vand_vx_i32m1(v, 1, vl);
        vbool32_t meven = __riscv_vmseq_vx_i32m1_b32(lsb, 0, vl);
        vint32m1_t vout = __riscv_vmerge_vvm_i32m1(vodd, veven, meven, vl);

        __riscv_vsse32_v_i32m1(base, byte_stride, vout, vl);

        vint64m2_t vout64 = __riscv_vwadd_vx_i64m2(vout, 0, vl);
        vacc = __riscv_vadd_vv_i64m2(vacc, vout64, vl);
        j += (int)vl;
    }

    vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero, vlmax);
    int64_t sum = 0;
    __riscv_vse64_v_i64m1(&sum, vred, (size_t)1);
    return (int)sum;
}
