/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2530
 * Dataset record id: teacher::codenet_5b32aaee59368bff_variant_a::grounded_direct_v1
 * sample_id: codenet_5b32aaee59368bff_variant_a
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
int stride_gcd_reduce_and_trim(int *data, int n, int stride, int threshold, int *gcd_out) {
    if (gcd_out != 0) {
        *gcd_out = 0;
    }
    if (data == 0 || gcd_out == 0 || n <= 0 || stride <= 0) {
        return 0;
    }
    if (threshold < 0) {
        threshold = -threshold;
    }

    int i = 0;
    int g = 0;
    while (i < n) {
        int raw = *(data + i);
        long long t = (long long)raw;
        if (t < 0) {
            t = -t;
        }
        int x = (t > 2147483647LL) ? 2147483647 : (int)t;

        if (x != 0) {
            if (g == 0) {
                g = x;
            } else {
                int a = g;
                int b = x;
                while (b != 0) {
                    int r = a % b;
                    a = b;
                    b = r;
                }
                g = a;
            }
        }
        i += stride;
    }

    int changed = 0;
    i = 0;
    while (i < n) {
        int v = *(data + i);
        if (g > 1 && (v > threshold || v < -threshold)) {
            int rem = v % g;
            if (rem != 0) {
                *(data + i) = v - rem;
                changed += 1;
            }
        }
        i += stride;
    }

    *gcd_out = g;
    return changed;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stride_gcd_reduce_and_trim(int *data, int n, int stride, int threshold, int *gcd_out)
{
    if (gcd_out != 0) {
        *gcd_out = 0;
    }
    if (data == 0 || gcd_out == 0 || n <= 0 || stride <= 0) {
        return 0;
    }
    if (threshold < 0) {
        threshold = -threshold;
    }

    int g = 0;
    for (int i = 0; i < n; i += stride) {
        int raw = data[i];
        long long t = (long long)raw;
        if (t < 0) {
            t = -t;
        }
        int x = (t > 2147483647LL) ? 2147483647 : (int)t;

        if (x != 0) {
            if (g == 0) {
                g = x;
            } else {
                int a = g;
                int b = x;
                while (b != 0) {
                    int r = a % b;
                    a = b;
                    b = r;
                }
                g = a;
            }
        }
    }

    *gcd_out = g;
    if (g <= 1) {
        return 0;
    }

    int count = (n - 1) / stride + 1;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);

    vint32m1_t vcount = __riscv_vmv_v_x_i32m1(0, vlmax);
    const vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vlmax);
    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int k = 0; k < count; k += (int)vlmax) {
        int remaining = count - k;
        size_t chunk = (remaining < (int)vlmax) ? (size_t)remaining : vlmax;
        vbool32_t mvalid = __riscv_vmsltu_vx_u32m1_b32(vid, chunk, vlmax);

        int *base = data + (ptrdiff_t)k * (ptrdiff_t)stride;
        vint32m1_t vs = __riscv_vlse32_v_i32m1_m(mvalid, (const int32_t *)base, byte_stride, vlmax);

        vbool32_t mgt = __riscv_vmsgt_vx_i32m1_b32(vs, threshold, vlmax);
        vbool32_t mlt = __riscv_vmslt_vx_i32m1_b32(vs, -threshold, vlmax);
        vbool32_t mcond = __riscv_vmor_mm_b32(mgt, mlt, vlmax);

        vint32m1_t vrem = __riscv_vrem_vx_i32m1(vs, g, vlmax);
        vbool32_t mrem = __riscv_vmsne_vx_i32m1_b32(vrem, 0, vlmax);

        vbool32_t mchange = __riscv_vmand_mm_b32(mvalid, __riscv_vmand_mm_b32(mcond, mrem, vlmax), vlmax);

        vint32m1_t vnew = __riscv_vsub_vv_i32m1(vs, vrem, vlmax);
        vint32m1_t vout = __riscv_vmerge_vvm_i32m1(vs, vnew, mchange, vlmax);
        __riscv_vsse32_v_i32m1_m(mvalid, (int32_t *)base, byte_stride, vout, vlmax);

        vint32m1_t vincr = __riscv_vmerge_vvm_i32m1(vzero, vone, mchange, vlmax);
        vcount = __riscv_vadd_vv_i32m1(vcount, vincr, vlmax);
    }

    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vcount, vzero, vlmax);
    int32_t lane0[1];
    __riscv_vse32_v_i32m1(lane0, vred, 1);
    return lane0[0];
}
