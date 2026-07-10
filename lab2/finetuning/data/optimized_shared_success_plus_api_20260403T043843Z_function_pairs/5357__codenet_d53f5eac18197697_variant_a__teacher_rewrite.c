/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5357
 * Dataset record id: teacher::codenet_d53f5eac18197697_variant_a::grounded_direct_v1
 * sample_id: codenet_d53f5eac18197697_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_retry_fission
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
int gcd_reduce_stride(const int *arr, int n, int stride)
{
    if (arr == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int idx = 0;
    int g = arr[0];
    if (g < 0) {
        g = -g;
    }

    idx = 1;
    while (idx < n) {
        int v = *(arr + idx * stride);
        if (v < 0) {
            v = -v;
        }

        if (v != 0) {
            if (g == 0) {
                g = v;
            } else {
                int x = g;
                int y = v;
                int a = x % y;
                while (a != 0) {
                    x = y;
                    y = a;
                    a = x % y;
                }
                g = y;
            }
        }

        idx++;
    }

    return g;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int gcd_reduce_stride(const int *arr, int n, int stride)
{
    if (arr == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    size_t nn = (size_t)n;
    size_t vlmax = __riscv_vsetvl_e32m1(nn);

    vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);

    vint32m1_t vacc = __riscv_vlse32_v_i32m1(arr, byte_stride, vlmax);
    vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vacc, 0, vlmax);
    vint32m1_t vneg = __riscv_vrsub_vx_i32m1(vacc, 0, vlmax);
    vacc = __riscv_vmerge_vvm_i32m1(vneg, vacc, mneg, vlmax);

    size_t idx = vlmax;
    while (idx < nn) {
        size_t remaining = nn - idx;
        const int *base = arr + (ptrdiff_t)idx * (ptrdiff_t)stride;

        vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)remaining, vlmax);
        vint32m1_t vx = __riscv_vlse32_v_i32m1_m(m, base, byte_stride, vlmax);
        vx = __riscv_vmerge_vvm_i32m1(vx, vzero, m, vlmax);

        mneg = __riscv_vmslt_vx_i32m1_b32(vx, 0, vlmax);
        vneg = __riscv_vrsub_vx_i32m1(vx, 0, vlmax);
        vx = __riscv_vmerge_vvm_i32m1(vneg, vx, mneg, vlmax);

        vint32m1_t a = vacc;
        vint32m1_t b = vx;
        vbool32_t mb = __riscv_vmsne_vx_i32m1_b32(b, 0, vlmax);
        while (__riscv_vfirst_m_b32(mb, vlmax) >= 0) {
            vint32m1_t b_old = b;
            vint32m1_t r = __riscv_vrem_vv_i32m1_m(mb, a, b_old, vlmax);
            b = __riscv_vmerge_vvm_i32m1(r, vzero, mb, vlmax);
            a = __riscv_vmerge_vvm_i32m1(b_old, a, mb, vlmax);
            mb = __riscv_vmsne_vx_i32m1_b32(b, 0, vlmax);
        }
        vacc = a;

        idx += vlmax;
    }

    int lane_buf[vlmax];
    __riscv_vse32_v_i32m1(lane_buf, vacc, vlmax);

    int g = lane_buf[0];
    if (g < 0) {
        g = -g;
    }

    for (size_t lane = 1; lane < vlmax; ++lane) {
        int v = lane_buf[lane];
        if (v < 0) {
            v = -v;
        }

        if (v != 0) {
            if (g == 0) {
                g = v;
            } else {
                int x = g;
                int y = v;
                int a = x % y;
                while (a != 0) {
                    x = y;
                    y = a;
                    a = x % y;
                }
                g = y;
            }
        }
    }

    return g;
}
