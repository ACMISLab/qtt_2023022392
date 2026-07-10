/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2338
 * Dataset record id: teacher::codenet_54f0e83f926dda84_variant_a::grounded_direct_v1
 * sample_id: codenet_54f0e83f926dda84_variant_a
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
int detect_strided_hotspots(const int *arr, int n, int stride, int window, int threshold, int *hotspot) {
    if (!arr || !hotspot || n <= 0 || stride <= 0 || window <= 0) {
        return 0;
    }

    for (int i = 0; i < n; ++i) {
        hotspot[i] = 0;
    }

    int total = 0;

    for (int base = 0; base < stride && base < n; ++base) {
        int running_sum = 0;
        int active_len = 0;

        for (int i = base; i < n; i += stride) {
            running_sum += arr[i];
            active_len += 1;

            if (active_len > window) {
                int drop_idx = i - window * stride;
                running_sum -= arr[drop_idx];
                active_len = window;
            }

            if (active_len == window) {
                int prev = (i >= stride) ? arr[i - stride] : arr[i];
                if (running_sum >= threshold && arr[i] >= prev) {
                    hotspot[i] = 1;
                    total += 1;
                } else if (running_sum < threshold / 2) {
                    hotspot[i] = 0;
                }
            }
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int detect_strided_hotspots(const int *arr, int n, int stride, int window, int threshold, int *hotspot)
{
    if (!arr || !hotspot || n <= 0 || stride <= 0 || window <= 0) {
        return 0;
    }

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t zeros = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(hotspot + i, zeros, vl);
        i += (int)vl;
    }

    int base_count = (stride < n) ? stride : n;

    for (int base_offset = 0; base_offset < base_count; ) {
        size_t vlb = __riscv_vsetvl_e32m1((size_t)(base_count - base_offset));
        vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlb);
        vint32m1_t vprev = __riscv_vmv_v_x_i32m1(0, vlb);
        vint32m1_t vones = __riscv_vmv_v_x_i32m1(1, vlb);

        for (int k = 0; ; ++k) {
            long start = (long)base_offset + (long)k * (long)stride;
            if (start >= (long)n) {
                break;
            }

            long row_remaining = (long)n - start;
            size_t vl = __riscv_vsetvl_e32m1((size_t)((row_remaining < (long)vlb) ? row_remaining : (long)vlb));
            vint32m1_t vcur = __riscv_vle32_v_i32m1(arr + start, vl);

            if (k == 0) {
                vprev = vcur;
            }

            vsum = __riscv_vadd_vv_i32m1(vsum, vcur, vl);

            if (k >= window) {
                long drop_start = (long)base_offset + (long)(k - window) * (long)stride;
                vint32m1_t vdrop = __riscv_vle32_v_i32m1(arr + drop_start, vl);
                vsum = __riscv_vsub_vv_i32m1(vsum, vdrop, vl);
            }

            if (k >= window - 1) {
                vbool32_t msum = __riscv_vmsge_vx_i32m1_b32(vsum, threshold, vl);
                vbool32_t mge = __riscv_vmsge_vv_i32m1_b32(vcur, vprev, vl);
                vbool32_t m = __riscv_vmand_mm_b32(msum, mge, vl);
                __riscv_vse32_v_i32m1_m(m, hotspot + start, vones, vl);
            }

            vprev = vcur;
        }

        base_offset += (int)vlb;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);
    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vhot = __riscv_vle32_v_i32m1(hotspot + i, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, vhot, vl);
        i += (int)vl;
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    int out[1];
    __riscv_vse32_v_i32m1(out, vred, __riscv_vsetvl_e32m1(1));
    return out[0];
}
