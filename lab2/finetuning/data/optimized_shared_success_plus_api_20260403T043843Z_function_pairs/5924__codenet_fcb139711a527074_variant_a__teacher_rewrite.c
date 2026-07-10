/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5924
 * Dataset record id: teacher::codenet_fcb139711a527074_variant_a::grounded_direct_v1
 * sample_id: codenet_fcb139711a527074_variant_a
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
long long reduce_stride_gcd_sum(const int *arr, int n, int stride, int min_magnitude, long long *selected_sum) {
    if (arr == 0 || selected_sum == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int idx = 0;
    long long gcd_acc = 0;
    long long sum_acc = 0;

    while (idx < n) {
        long long v = (long long)arr[idx];
        long long mag = (v < 0) ? -v : v;

        if (mag >= (long long)min_magnitude) {
            sum_acc += v;

            if (gcd_acc == 0) {
                gcd_acc = mag;
            } else {
                long long a = gcd_acc;
                long long b = mag;
                while (b != 0) {
                    long long r = a % b;
                    a = b;
                    b = r;
                }
                gcd_acc = a;
            }
        }

        idx += stride;
    }

    *selected_sum = sum_acc;
    return gcd_acc;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long reduce_stride_gcd_sum(const int *arr, int n, int stride, int min_magnitude, long long *selected_sum)
{
    if (arr == 0 || selected_sum == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    const long long min_mag_ll = (long long)min_magnitude;
    size_t count = (size_t)((n + stride - 1) / stride);
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int32_t);

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vuint64m2_t vzero_u64 = __riscv_vmv_v_x_u64m2(0, vlmax);
    vint64m2_t vzero_i64 = __riscv_vmv_v_x_i64m2(0, vlmax);

    vint64m2_t sum_vec = __riscv_vmv_v_x_i64m2(0, vlmax);
    vuint64m2_t gcd_vec = __riscv_vmv_v_x_u64m2(0, vlmax);

    size_t pos = 0;
    for (; pos + vlmax <= count; pos += vlmax) {
        const int32_t *base = (const int32_t *)(arr + (ptrdiff_t)pos * (ptrdiff_t)stride);
        vint32m1_t v32 = __riscv_vlse32_v_i32m1(base, byte_stride, vlmax);
        vint64m2_t v64 = __riscv_vwadd_vx_i64m2(v32, 0, vlmax);

        vbool32_t mneg = __riscv_vmslt_vx_i64m2_b32(v64, 0, vlmax);
        vint64m2_t vabs = __riscv_vmerge_vvm_i64m2(v64, __riscv_vneg_v_i64m2(v64, vlmax), mneg, vlmax);

        vbool32_t msel = __riscv_vmsge_vx_i64m2_b32(vabs, (int64_t)min_mag_ll, vlmax);
        sum_vec = __riscv_vadd_vv_i64m2(sum_vec, __riscv_vmerge_vvm_i64m2(vzero_i64, v64, msel, vlmax), vlmax);

        vuint64m2_t mag_u64 = __riscv_vreinterpret_v_i64m2_u64m2(vabs);
        vuint64m2_t b = __riscv_vmerge_vvm_u64m2(vzero_u64, mag_u64, msel, vlmax);

        vuint64m2_t a = gcd_vec;
        vuint64m2_t bb = b;
        vbool32_t active = __riscv_vmsne_vx_u64m2_b32(bb, 0, vlmax);
        while (__riscv_vcpop_m_b32(active, vlmax) != 0) {
            vuint64m2_t r = __riscv_vremu_vv_u64m2(a, bb, vlmax);
            vuint64m2_t new_a = __riscv_vmerge_vvm_u64m2(a, bb, active, vlmax);
            vuint64m2_t new_b = __riscv_vmerge_vvm_u64m2(bb, r, active, vlmax);
            a = new_a;
            bb = new_b;
            active = __riscv_vmsne_vx_u64m2_b32(bb, 0, vlmax);
        }
        gcd_vec = a;
    }

    long long sum_tail = 0;
    uint64_t gcd_tail = 0;
    for (; pos < count; ++pos) {
        long long v = (long long)arr[(ptrdiff_t)pos * (ptrdiff_t)stride];
        uint64_t mag = (v < 0) ? (uint64_t)(-v) : (uint64_t)v;
        if (mag >= (uint64_t)min_mag_ll) {
            sum_tail += v;
            if (gcd_tail == 0) {
                gcd_tail = mag;
            } else {
                uint64_t a = gcd_tail;
                uint64_t b = mag;
                while (b != 0) {
                    uint64_t r = a % b;
                    a = b;
                    b = r;
                }
                gcd_tail = a;
            }
        }
    }

    vint64m1_t sum_red = __riscv_vredsum_vs_i64m2_i64m1(sum_vec, __riscv_vmv_v_x_i64m1(0, 1), vlmax);
    long long sum_vec_acc = (long long)__riscv_vmv_x_s_i64m1_i64(sum_red);

    uint64_t gcd_buf[vlmax];
    __riscv_vse64_v_u64m2(gcd_buf, gcd_vec, vlmax);
    uint64_t gcd_vec_acc = 0;
    for (size_t i = 0; i < vlmax; ++i) {
        uint64_t g = gcd_buf[i];
        if (g == 0) {
            continue;
        }
        if (gcd_vec_acc == 0) {
            gcd_vec_acc = g;
            continue;
        }
        uint64_t a = gcd_vec_acc;
        uint64_t b = g;
        while (b != 0) {
            uint64_t r = a % b;
            a = b;
            b = r;
        }
        gcd_vec_acc = a;
    }

    long long total_sum = sum_vec_acc + sum_tail;
    *selected_sum = total_sum;

    uint64_t gcd_acc = gcd_vec_acc;
    if (gcd_acc == 0) {
        gcd_acc = gcd_tail;
    } else if (gcd_tail != 0) {
        uint64_t a = gcd_acc;
        uint64_t b = gcd_tail;
        while (b != 0) {
            uint64_t r = a % b;
            a = b;
            b = r;
        }
        gcd_acc = a;
    }

    return (long long)gcd_acc;
}
