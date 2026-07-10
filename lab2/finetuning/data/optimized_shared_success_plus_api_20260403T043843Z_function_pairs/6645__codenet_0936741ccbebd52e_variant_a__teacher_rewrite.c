/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6645
 * Dataset record id: teacher::codenet_0936741ccbebd52e_variant_a::whitelist_strict_v1
 * sample_id: codenet_0936741ccbebd52e_variant_a
 * split: val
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
int reverse_strided_threshold_sum(const int *src, int *dst, int n, int stride, int threshold) {
    if (!src || !dst || n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    int sum = 0;
    const int *rp = src + (n - 1);

    for (int i = 0; i < n; ++i) {
        int v = *(rp - i);

        if ((i % stride) == 0) {
            if (v > threshold) {
                v -= threshold;
            }
        } else if (v < threshold) {
            v += (threshold - v) / 2;
        }

        *(dst + i) = v;
        sum += v;
    }

    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reverse_strided_threshold_sum(const int *src, int *dst, int n, int stride, int threshold)
{
    if (!src || !dst || n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    const int *rp = src + (n - 1);
    ptrdiff_t neg_byte_stride = -(ptrdiff_t)sizeof(int);

    const size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vin = __riscv_vlse32_v_i32m1(rp - i, neg_byte_stride, vl);
        vint32m1_t vout = vin;

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vidx = __riscv_vadd_vx_u32m1(vid, (uint32_t)i, vl);
        vuint32m1_t vrem = __riscv_vremu_vx_u32m1(vidx, (uint32_t)stride, vl);
        vbool32_t mmul = __riscv_vmseq_vx_u32m1_b32(vrem, 0u, vl);

        vbool32_t mgt = __riscv_vmsgt_vx_i32m1_b32(vout, threshold, vl);
        vbool32_t msub = __riscv_vmand_mm_b32(mmul, mgt, vl);
        vint32m1_t vsub = __riscv_vsub_vx_i32m1(vout, threshold, vl);
        vout = __riscv_vmerge_vvm_i32m1(vout, vsub, msub, vl);

        vbool32_t mnotmul = __riscv_vmnot_m_b32(mmul, vl);
        vbool32_t mlt = __riscv_vmslt_vx_i32m1_b32(vout, threshold, vl);
        vbool32_t madj = __riscv_vmand_mm_b32(mnotmul, mlt, vl);
        vint32m1_t vdiff = __riscv_vrsub_vx_i32m1(vout, threshold, vl);
        vint32m1_t vhalf = __riscv_vsra_vx_i32m1(vdiff, 1, vl);
        vint32m1_t vadd = __riscv_vadd_vv_i32m1(vout, vhalf, vl);
        vout = __riscv_vmerge_vvm_i32m1(vout, vadd, madj, vl);

        __riscv_vse32_v_i32m1(dst + i, vout, vl);
        vsum = __riscv_vadd_vv_i32m1(vsum, vout, vl);
        i += (int)vl;
    }

    __riscv_vsetvl_e32m1(vlmax);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vlmax);

    int32_t sum = 0;
    size_t vl1 = __riscv_vsetvl_e32m1((size_t)1);
    __riscv_vse32_v_i32m1(&sum, vred, vl1);
    return (int)sum;
}
