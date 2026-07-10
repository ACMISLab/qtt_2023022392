/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6566
 * Dataset record id: teacher::codenet_5a2bd5c3ab5364f8_variant_a::invalid_symbol_blacklist_retry_v1
 * sample_id: codenet_5a2bd5c3ab5364f8_variant_a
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
int stride_conditional_accumulate(const int *src, int n, int stride, int limit, int *dst) {
    if (src == 0 || dst == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int total = 0;

    for (int lane = 0; lane < stride; ++lane) {
        int monotonic = 1;
        int has_prev = 0;
        int prev = 0;
        int lane_sum = 0;

        for (int idx = lane; idx < n; idx += stride) {
            int v = src[idx];
            lane_sum += v;

            if (has_prev && v < prev) {
                monotonic = 0;
            }

            if (v > limit) {
                dst[idx] = v - limit;
                total += dst[idx];
            } else {
                dst[idx] = 0;
            }

            prev = v;
            has_prev = 1;
        }

        if (monotonic && has_prev) {
            total += lane_sum;
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stride_conditional_accumulate(const int *src, int n, int stride, int limit, int *dst)
{
    if (src == 0 || dst == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int total = 0;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    for (int lane = 0; lane < stride; ++lane) {
        int monotonic = 1;
        int prev = 0;

        int count = 0;
        if (lane < n) {
            count = (n - lane + stride - 1) / stride;
        }

        if (count <= 0) {
            continue;
        }

        size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
        vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t vdstsum = __riscv_vmv_v_x_i32m1(0, vlmax);

        const int *src_base0 = src + lane;
        int *dst_base0 = dst + lane;

        for (int i = 0; i < count; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(count - i));
            const int *src_base = src_base0 + (ptrdiff_t)i * (ptrdiff_t)stride;
            int *dst_base = dst_base0 + (ptrdiff_t)i * (ptrdiff_t)stride;

            vint32m1_t vs = __riscv_vlse32_v_i32m1(src_base, byte_stride, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, vs, vl);

            vbool32_t m = __riscv_vmsgt_vx_i32m1_b32(vs, limit, vl);
            vint32m1_t vsub = __riscv_vsub_vx_i32m1(vs, limit, vl);
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t vout = __riscv_vmerge_vvm_i32m1(vzero, vsub, m, vl);

            __riscv_vsse32_v_i32m1(dst_base, byte_stride, vout, vl);
            vdstsum = __riscv_vadd_vv_i32m1(vdstsum, vout, vl);

            if (monotonic) {
                if (i == 0) {
                    __riscv_vse32_v_i32m1(&prev, vs, 1);
                }

                vint32m1_t vprev = __riscv_vslide1up_vx_i32m1(vs, prev, vl);
                vbool32_t ok = __riscv_vmsge_vv_i32m1_b32(vs, vprev, vl);
                if (__riscv_vcpop_m_b32(ok, vl) != (unsigned long)vl) {
                    monotonic = 0;
                }

                vint32m1_t vlast = __riscv_vslidedown_vx_i32m1(vs, vl - 1, vl);
                __riscv_vse32_v_i32m1(&prev, vlast, 1);
            }

            i += (int)vl;
        }

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t red_lane = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vlmax);
        int lane_sum = 0;
        __riscv_vse32_v_i32m1(&lane_sum, red_lane, 1);

        vint32m1_t red_dst = __riscv_vredsum_vs_i32m1_i32m1(vdstsum, vzero, vlmax);
        int dst_sum = 0;
        __riscv_vse32_v_i32m1(&dst_sum, red_dst, 1);

        total += dst_sum;
        if (monotonic) {
            total += lane_sum;
        }
    }

    return total;
}
