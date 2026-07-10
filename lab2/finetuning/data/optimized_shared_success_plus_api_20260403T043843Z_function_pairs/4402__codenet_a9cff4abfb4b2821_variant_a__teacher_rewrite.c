/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4402
 * Dataset record id: teacher::codenet_a9cff4abfb4b2821_variant_a::grounded_direct_v1
 * sample_id: codenet_a9cff4abfb4b2821_variant_a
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
int bounded_stride_reduce(const int *x, int n, int stride, int initial_cap, int budget, int *prefix_out)
{
    if (x == 0 || prefix_out == 0 || n <= 0 || stride <= 0 || initial_cap < 0 || budget < 0) {
        return 0;
    }

    int cap = initial_cap;
    int acc = 0;
    int picked = 0;

    for (int i = 0; i < n; ++i) {
        int v = x[i * stride];
        if (v < 0) {
            v = -v;
        }

        if (v <= cap && budget > 0) {
            int take = v;
            if (take > budget) {
                take = budget;
            }
            acc += take;
            budget -= take;
            cap = (take > 0) ? (take - 1) : 0;
            ++picked;
        } else {
            int penalty = v - cap;
            if (penalty > 0) {
                acc -= penalty;
            }
            if (cap < initial_cap) {
                ++cap;
            }
        }

        prefix_out[i] = acc;
    }

    return picked;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int bounded_stride_reduce(const int *x, int n, int stride, int initial_cap, int budget, int *prefix_out)
{
    if (x == 0 || prefix_out == 0 || n <= 0 || stride <= 0 || initial_cap < 0 || budget < 0) {
        return 0;
    }

    int cap = initial_cap;
    int acc = 0;
    int picked = 0;
    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int32_t);

    int i = 0;
    while (i < n && budget > 0) {
        int v = x[(ptrdiff_t)i * (ptrdiff_t)stride];
        if (v < 0) {
            v = -v;
        }

        if (v <= cap) {
            int take = v;
            if (take > budget) {
                take = budget;
            }
            acc += take;
            budget -= take;
            cap = (take > 0) ? (take - 1) : 0;
            ++picked;
        } else {
            int penalty = v - cap;
            if (penalty > 0) {
                acc -= penalty;
            }
            if (cap < initial_cap) {
                ++cap;
            }
        }

        prefix_out[i] = acc;
        ++i;
    }

    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        const int32_t *base = (const int32_t *)(x + (ptrdiff_t)i * (ptrdiff_t)stride);
        vint32m1_t vx = __riscv_vlse32_v_i32m1(base, byte_stride, vl);

        vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vx, 0, vl);
        vint32m1_t vabs = __riscv_vmerge_vvm_i32m1(vx, __riscv_vneg_v_i32m1(vx, vl), mneg, vl);

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vcap = __riscv_vadd_vx_u32m1(vid, (uint32_t)cap, vl);
        vcap = __riscv_vminu_vx_u32m1(vcap, (uint32_t)initial_cap, vl);
        vint32m1_t vcap_i32 = __riscv_vreinterpret_v_u32m1_i32m1(vcap);

        vint32m1_t vpen = __riscv_vsub_vv_i32m1(vabs, vcap_i32, vl);
        vpen = __riscv_vmax_vx_i32m1(vpen, 0, vl);
        vint32m1_t vdelta = __riscv_vneg_v_i32m1(vpen, vl);

        vint32m1_t scan = vdelta;
        const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        for (size_t off = 1; off < vl; off <<= 1) {
            vint32m1_t shifted = __riscv_vslideup_vx_i32m1(vzero, scan, off, vl);
            scan = __riscv_vadd_vv_i32m1(scan, shifted, vl);
        }

        vint32m1_t vout = __riscv_vadd_vx_i32m1(scan, acc, vl);
        __riscv_vse32_v_i32m1((int32_t *)(prefix_out + i), vout, vl);

        vint32m1_t vlast = __riscv_vslidedown_vx_i32m1(vout, vl - 1, vl);
        acc = __riscv_vmv_x_s_i32m1_i32(vlast);

        cap += (int)vl;
        if (cap > initial_cap) {
            cap = initial_cap;
        }

        i += (int)vl;
    }

    return picked;
}
