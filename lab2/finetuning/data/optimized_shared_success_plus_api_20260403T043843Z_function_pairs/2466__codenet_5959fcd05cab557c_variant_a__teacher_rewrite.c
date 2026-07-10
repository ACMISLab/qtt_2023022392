/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2466
 * Dataset record id: teacher::codenet_5959fcd05cab557c_variant_a::grounded_direct_v1
 * sample_id: codenet_5959fcd05cab557c_variant_a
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
int build_stride_peak_prefix(const int *signal, int n, int stride, int rise_threshold, int *marker, int *prefix_count) {
    if (signal == 0 || marker == 0 || prefix_count == 0 || n <= 0) {
        return 0;
    }

    if (stride <= 0) {
        stride = 1;
    }

    for (int i = 0; i < n; ++i) {
        marker[i] = 0;
    }

    for (int i = stride; i < n; ++i) {
        int prev = signal[i - stride];
        int curr = signal[i];
        int next = (i + stride < n) ? signal[i + stride] : curr;

        if (curr - prev >= rise_threshold && curr >= next) {
            marker[i] = 1;
        }
    }

    int counter = 0;
    for (int i = 0; i < n; ++i) {
        if (marker[i]) {
            counter += 1;
        } else if (i > 0 && signal[i] < signal[i - 1] && counter > 0) {
            counter -= 1;
        }
        prefix_count[i] = counter;
    }

    return counter;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_stride_peak_prefix(const int *signal, int n, int stride, int rise_threshold, int *marker, int *prefix_count)
{
    if (signal == 0 || marker == 0 || prefix_count == 0 || n <= 0) {
        return 0;
    }

    if (stride <= 0) {
        stride = 1;
    }

    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(marker + i, vz, vl);
        i += (int)vl;
    }

    if (stride < n) {
        int idx = stride;
        while (idx < n) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - idx));

            vint32m1_t vcurr = __riscv_vle32_v_i32m1(signal + idx, vl);
            vint32m1_t vprev = __riscv_vle32_v_i32m1(signal + idx - stride, vl);
            vint32m1_t vdiff = __riscv_vsub_vv_i32m1(vcurr, vprev, vl);

            vbool32_t m_rise = __riscv_vmsge_vx_i32m1_b32(vdiff, rise_threshold, vl);

            vint32m1_t vnext;
            int avail_next = n - (idx + stride);
            if (avail_next > 0) {
                vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
                vbool32_t m_next = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)avail_next, vl);
                vnext = __riscv_vle32_v_i32m1_tum(m_next, vcurr, signal + idx + stride, vl);
            } else {
                vnext = vcurr;
            }

            vbool32_t m_peak = __riscv_vmsge_vv_i32m1_b32(vcurr, vnext, vl);
            vbool32_t m = __riscv_vmand_mm_b32(m_rise, m_peak, vl);

            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t vout = __riscv_vmerge_vxm_i32m1(vzero, 1, m, vl);
            __riscv_vse32_v_i32m1(marker + idx, vout, vl);

            idx += (int)vl;
        }
    }

    int counter = 0;
    for (int j = 0; j < n; ++j) {
        if (marker[j]) {
            counter += 1;
        } else if (j > 0 && signal[j] < signal[j - 1] && counter > 0) {
            counter -= 1;
        }
        prefix_count[j] = counter;
    }

    return counter;
}
