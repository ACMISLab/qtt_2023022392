/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4236
 * Dataset record id: teacher::codenet_a2af420ed5406ae9_variant_a::grounded_direct_v1
 * sample_id: codenet_a2af420ed5406ae9_variant_a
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
int compress_stride_with_gcd(int *data, int length, int stride, int threshold) {
    if (data == 0 || length <= 0 || stride <= 0) return 0;

    int gcd_acc = 0;
    int idx = 0;
    while (idx < length) {
        int v = data[idx];
        if (v < 0) v = -v;
        if (v != 0) {
            if (gcd_acc == 0) {
                gcd_acc = v;
            } else {
                int a = gcd_acc;
                int b = v;
                while (b != 0) {
                    int r = a % b;
                    a = b;
                    b = r;
                }
                gcd_acc = a;
            }
        }
        idx += stride;
    }

    if (gcd_acc == 0) return 0;

    idx = 0;
    int changed = 0;
    int reduced_sum = 0;
    while (idx < length) {
        int *slot = data + idx;
        int x = *slot;
        int ax = x < 0 ? -x : x;

        if (ax >= threshold) {
            int sign = x < 0 ? -1 : 1;
            int y = ax % gcd_acc;
            if (y == 0) y = gcd_acc;
            y *= sign;
            if (y != x) {
                *slot = y;
                changed++;
            }
        }

        reduced_sum += *slot;
        idx += stride;
    }

    return changed > 0 ? reduced_sum : gcd_acc;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int compress_stride_with_gcd(int *data, int length, int stride, int threshold)
{
    if (data == 0 || length <= 0 || stride <= 0) return 0;

    int gcd_acc = 0;
    int idx = 0;
    while (idx < length) {
        int v = data[idx];
        if (v < 0) v = -v;
        if (v != 0) {
            if (gcd_acc == 0) {
                gcd_acc = v;
            } else {
                int a = gcd_acc;
                int b = v;
                while (b != 0) {
                    int r = a % b;
                    a = b;
                    b = r;
                }
                gcd_acc = a;
            }
        }
        idx += stride;
    }

    if (gcd_acc == 0) return 0;

    int count = (length - 1) / stride + 1;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
    vint32m1_t vsum_acc = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vchg_acc = __riscv_vmv_v_x_i32m1(0, vlmax);

    int i = 0;
    int vec_count = count - (count % (int)vlmax);
    for (; i < vec_count; i += (int)vlmax) {
        size_t vl = vlmax;
        vint32m1_t vx = __riscv_vlse32_v_i32m1((const int32_t *)(data + (ptrdiff_t)i * stride), byte_stride, vl);

        vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vx, 0, vl);
        vint32m1_t vx_neg = __riscv_vneg_v_i32m1(vx, vl);
        vint32m1_t vabs = __riscv_vmerge_vvm_i32m1(vx, vx_neg, mneg, vl);

        vbool32_t mlt_thr = __riscv_vmslt_vx_i32m1_b32(vabs, threshold, vl);

        vint32m1_t vrem = __riscv_vrem_vx_i32m1(vabs, gcd_acc, vl);
        vbool32_t mrem0 = __riscv_vmseq_vx_i32m1_b32(vrem, 0, vl);
        vint32m1_t vgcd = __riscv_vmv_v_x_i32m1(gcd_acc, vl);
        vint32m1_t vmod = __riscv_vmerge_vvm_i32m1(vrem, vgcd, mrem0, vl);

        vint32m1_t vmod_neg = __riscv_vneg_v_i32m1(vmod, vl);
        vint32m1_t vsigned = __riscv_vmerge_vvm_i32m1(vmod, vmod_neg, mneg, vl);

        vint32m1_t vnew = __riscv_vmerge_vvm_i32m1(vsigned, vx, mlt_thr, vl);

        __riscv_vsse32_v_i32m1((int32_t *)(data + (ptrdiff_t)i * stride), byte_stride, vnew, vl);

        vsum_acc = __riscv_vadd_vv_i32m1(vsum_acc, vnew, vl);

        vbool32_t mchg = __riscv_vmsne_vv_i32m1_b32(vnew, vx, vl);
        vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vchg_inc = __riscv_vmerge_vvm_i32m1(vzero, vone, mchg, vl);
        vchg_acc = __riscv_vadd_vv_i32m1(vchg_acc, vchg_inc, vl);
    }

    int reduced_sum = 0;
    int changed = 0;
    {
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t vsum_red = __riscv_vredsum_vs_i32m1_i32m1(vsum_acc, vzero, vlmax);
        vint32m1_t vchg_red = __riscv_vredsum_vs_i32m1_i32m1(vchg_acc, vzero, vlmax);
        reduced_sum = __riscv_vmv_x_s_i32m1_i32(vsum_red);
        changed = __riscv_vmv_x_s_i32m1_i32(vchg_red);
    }

    for (; i < count; ++i) {
        int *slot = data + (ptrdiff_t)i * stride;
        int x = *slot;
        int ax = x < 0 ? -x : x;

        if (ax >= threshold) {
            int sign = x < 0 ? -1 : 1;
            int y = ax % gcd_acc;
            if (y == 0) y = gcd_acc;
            y *= sign;
            if (y != x) {
                *slot = y;
                ++changed;
            }
        }

        reduced_sum += *slot;
    }

    return changed > 0 ? reduced_sum : gcd_acc;
}
