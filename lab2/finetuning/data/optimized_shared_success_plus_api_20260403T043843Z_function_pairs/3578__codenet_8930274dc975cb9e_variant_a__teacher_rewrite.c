/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3578
 * Dataset record id: teacher::codenet_8930274dc975cb9e_variant_a::grounded_direct_v1
 * sample_id: codenet_8930274dc975cb9e_variant_a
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
long long reduce_stride_gcd(const int *arr, int n, int stride, int threshold) {
    int i = 0;
    long long gcd_acc = 0;
    long long fallback_sum = 0;

    if (arr == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    while (i < n) {
        long long v = arr[i * stride];
        if (v < 0) {
            v = -v;
        }

        if (v >= (long long)threshold) {
            if (gcd_acc == 0) {
                gcd_acc = v;
            } else {
                long long a = gcd_acc;
                long long b = v;
                while (b != 0) {
                    long long r = a % b;
                    a = b;
                    b = r;
                }
                gcd_acc = a;
            }
        } else {
            fallback_sum += v;
        }

        i++;
    }

    return gcd_acc != 0 ? gcd_acc : fallback_sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long reduce_stride_gcd(const int *arr, int n, int stride, int threshold)
{
    long long gcd_acc = 0;

    if (arr == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    const int *p = arr;
    for (int i = 0; i < n; ++i) {
        long long v = (long long)(*p);
        if (v < 0) {
            v = -v;
        }

        if (v >= (long long)threshold) {
            if (gcd_acc == 0) {
                gcd_acc = v;
            } else {
                long long a = gcd_acc;
                long long b = v;
                while (b != 0) {
                    long long r = a % b;
                    a = b;
                    b = r;
                }
                gcd_acc = a;
            }
        }
        p += stride;
    }

    if (gcd_acc != 0) {
        return gcd_acc;
    }

    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    const size_t vlmax = __riscv_vsetvl_e64m2((size_t)n);
    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

    size_t i = 0;
    while (i < (size_t)n) {
        size_t vl = __riscv_vsetvl_e64m2((size_t)n - i);
        const int *base = arr + (ptrdiff_t)i * stride;
        vint32m1_t v32 = __riscv_vlse32_v_i32m1(base, byte_stride, vl);
        vint64m2_t v64 = __riscv_vwadd_vx_i64m2(v32, 0, vl);
        vbool32_t mneg = __riscv_vmslt_vx_i64m2_b32(v64, 0, vl);
        vint64m2_t vneg = __riscv_vneg_v_i64m2(v64, vl);
        vint64m2_t vabs = __riscv_vmerge_vvm_i64m2(v64, vneg, mneg, vl);
        vacc = __riscv_vadd_vv_i64m2(vacc, vabs, vl);
        i += vl;
    }

    size_t vl1 = __riscv_vsetvl_e64m1(1);
    vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vl1);
    vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero, vlmax);
    long reduced[1];
    __riscv_vse64_v_i64m1(reduced, vred, vl1);
    return (long long)reduced[0];
}
