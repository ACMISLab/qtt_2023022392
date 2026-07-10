/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1042
 * Dataset record id: teacher::codenet_24f2a5e41552395e_variant_a::grounded_direct_v1
 * sample_id: codenet_24f2a5e41552395e_variant_a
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
long long strided_conditional_product(const int *arr, int n, int r, int stride) {
    if (arr == 0 || n <= 0 || r <= 0 || stride <= 0) {
        return 0;
    }

    if (r == 1) {
        long long sum = 0;
        for (int i = 0; i < n; i += stride) {
            if (arr[i] > 0) {
                sum += arr[i];
            }
        }
        return sum;
    }

    double product = 1.0;
    long long penalty = 0;
    int taken = 0;

    for (int i = 0; i < n && taken < r; i += stride) {
        int v = arr[i];
        if (v > 0) {
            double numerator = (double)(v + r - taken);
            double denominator = (double)(taken + 1);
            product *= numerator / denominator;
            taken++;
        } else if (v < 0) {
            penalty += (long long)(-v);
        }
    }

    if (taken == 0) {
        return 0;
    }

    long long score = (long long)(product + 0.5);
    if (score > penalty) {
        return score - penalty;
    }
    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long strided_conditional_product(const int *arr, int n, int r, int stride)
{
    if (arr == 0 || n <= 0 || r <= 0 || stride <= 0) {
        return 0;
    }

    if (r == 1) {
        ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
        size_t slots = (size_t)(((long long)n + (long long)stride - 1LL) / (long long)stride);
        size_t vlmax = __riscv_vsetvl_e32m1(slots);

        vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

        size_t done = 0;
        while (done < slots) {
            size_t vl = __riscv_vsetvl_e32m1(slots - done);
            const int *base = arr + (ptrdiff_t)done * (ptrdiff_t)stride;
            vint32m1_t v = __riscv_vlse32_v_i32m1(base, byte_stride, vl);
            vbool32_t mpos = __riscv_vmsgt_vx_i32m1_b32(v, 0, vl);
            vint64m2_t v64 = __riscv_vsext_vf2_i64m2(v, vl);
            vacc = __riscv_vadd_vv_i64m2_m(mpos, vacc, v64, vl);
            done += vl;
        }

        size_t one = __riscv_vsetvl_e64m1(1);
        vint64m1_t vinit = __riscv_vmv_v_x_i64m1(0, one);
        size_t vl = __riscv_vsetvl_e64m2(vlmax);
        vint64m1_t vres = __riscv_vredsum_vs_i64m2_i64m1(vacc, vinit, vl);

        long long sum;
        __riscv_vse64_v_i64m1((int64_t *)&sum, vres, one);
        return sum;
    }

    double product = 1.0;
    long long penalty = 0;
    int taken = 0;

    for (int i = 0; i < n && taken < r; i += stride) {
        int v = arr[i];
        if (v > 0) {
            double numerator = (double)(v + r - taken);
            double denominator = (double)(taken + 1);
            product *= numerator / denominator;
            taken++;
        } else if (v < 0) {
            penalty += (long long)(-v);
        }
    }

    if (taken == 0) {
        return 0;
    }

    long long score = (long long)(product + 0.5);
    if (score > penalty) {
        return score - penalty;
    }
    return 0;
}
