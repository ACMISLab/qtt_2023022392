/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1638
 * Dataset record id: teacher::codenet_3a6e7a079792a382_variant_a::grounded_direct_v1
 * sample_id: codenet_3a6e7a079792a382_variant_a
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
int scan_divisor_stride_reduce(const int *arr, int n, int target, int stride, int *divisors, int max_divisors, long long *score) {
    if (arr == 0 || divisors == 0 || score == 0 || n <= 0 || target <= 0 || stride <= 0 || max_divisors <= 0) {
        return 0;
    }

    long long acc = 0;
    int divisor_count = 0;

    for (int d = 1; (long long)d * (long long)d <= (long long)target; ++d) {
        if (target % d != 0) {
            continue;
        }

        int q = target / d;

        if (divisor_count < max_divisors) {
            divisors[divisor_count++] = d;
        }

        for (int i = (d - 1) % stride; i < n; i += stride) {
            int v = arr[i];
            if (v >= d && v % d == 0) {
                acc += (long long)(v / d);
            } else if (v > d) {
                acc -= (long long)(v - d);
            } else {
                acc -= (long long)(d - v);
            }
        }

        if (q != d) {
            if (divisor_count < max_divisors) {
                divisors[divisor_count++] = q;
            }

            for (int i = (q - 1) % stride; i < n; i += stride) {
                int v = arr[i];
                if (v >= q && v % q == 0) {
                    acc += (long long)(v / q);
                } else if (v > q) {
                    acc -= (long long)(v - q);
                } else {
                    acc -= (long long)(q - v);
                }
            }
        }
    }

    *score = acc;
    return divisor_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int scan_divisor_stride_reduce(const int *arr, int n, int target, int stride, int *divisors, int max_divisors, long long *score)
{
    if (arr == 0 || divisors == 0 || score == 0 || n <= 0 || target <= 0 || stride <= 0 || max_divisors <= 0) {
        return 0;
    }

    long long acc = 0;
    int divisor_count = 0;

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);

    for (int d = 1; (long long)d * (long long)d <= (long long)target; ++d) {
        if (target % d != 0) {
            continue;
        }

        int q = target / d;

        if (divisor_count < max_divisors) {
            divisors[divisor_count++] = d;
        }

        {
            int start = (d - 1) % stride;
            int idx = start;
            vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

            while (idx < n) {
                long long remll =
                    ((long long)n - (long long)idx + (long long)stride - 1LL) / (long long)stride;
                size_t vl = (remll < (long long)vlmax) ? (size_t)remll : vlmax;

                vint32m1_t v = __riscv_vlse32_v_i32m1((const int32_t *)(arr + idx), byte_stride, vl);
                vbool32_t m_ge = __riscv_vmsge_vx_i32m1_b32(v, d, vl);
                vint32m1_t vrem = __riscv_vrem_vx_i32m1(v, d, vl);
                vbool32_t m_rem0 = __riscv_vmseq_vx_i32m1_b32(vrem, 0, vl);
                vbool32_t m_div = __riscv_vmand_mm_b32(m_ge, m_rem0, vl);

                vint32m1_t vdiv = __riscv_vdiv_vx_i32m1(v, d, vl);
                vint32m1_t vdiff = __riscv_vsub_vx_i32m1(v, d, vl);
                vbool32_t m_neg = __riscv_vmslt_vx_i32m1_b32(vdiff, 0, vl);
                vint32m1_t vzero32 = __riscv_vmv_v_x_i32m1(0, vl);
                vint32m1_t vnegdiff = __riscv_vsub_vv_i32m1(vzero32, vdiff, vl);
                vint32m1_t vabs = __riscv_vmerge_vvm_i32m1(vdiff, vnegdiff, m_neg, vl);
                vint32m1_t vnegabs = __riscv_vsub_vv_i32m1(vzero32, vabs, vl);

                vint32m1_t vcontrib = __riscv_vmerge_vvm_i32m1(vnegabs, vdiv, m_div, vl);
                vint64m2_t vcontrib64 = __riscv_vsext_vf2_i64m2(vcontrib, vl);
                vacc = __riscv_vadd_vv_i64m2(vacc, vcontrib64, vl);

                idx += (int)((size_t)stride * vl);
            }

            vint64m1_t vzero = __riscv_vmv_v_x_i64m1((int64_t)0, vlmax);
            vint64m1_t vsum = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero, vlmax);
            int64_t sum_scalar = 0;
            __riscv_vse64_v_i64m1(&sum_scalar, vsum, 1);
            acc += (long long)sum_scalar;
        }

        if (q != d) {
            if (divisor_count < max_divisors) {
                divisors[divisor_count++] = q;
            }

            int start = (q - 1) % stride;
            int idx = start;
            vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

            while (idx < n) {
                long long remll =
                    ((long long)n - (long long)idx + (long long)stride - 1LL) / (long long)stride;
                size_t vl = (remll < (long long)vlmax) ? (size_t)remll : vlmax;

                vint32m1_t v = __riscv_vlse32_v_i32m1((const int32_t *)(arr + idx), byte_stride, vl);
                vbool32_t m_ge = __riscv_vmsge_vx_i32m1_b32(v, q, vl);
                vint32m1_t vrem = __riscv_vrem_vx_i32m1(v, q, vl);
                vbool32_t m_rem0 = __riscv_vmseq_vx_i32m1_b32(vrem, 0, vl);
                vbool32_t m_div = __riscv_vmand_mm_b32(m_ge, m_rem0, vl);

                vint32m1_t vdiv = __riscv_vdiv_vx_i32m1(v, q, vl);
                vint32m1_t vdiff = __riscv_vsub_vx_i32m1(v, q, vl);
                vbool32_t m_neg = __riscv_vmslt_vx_i32m1_b32(vdiff, 0, vl);
                vint32m1_t vzero32 = __riscv_vmv_v_x_i32m1(0, vl);
                vint32m1_t vnegdiff = __riscv_vsub_vv_i32m1(vzero32, vdiff, vl);
                vint32m1_t vabs = __riscv_vmerge_vvm_i32m1(vdiff, vnegdiff, m_neg, vl);
                vint32m1_t vnegabs = __riscv_vsub_vv_i32m1(vzero32, vabs, vl);

                vint32m1_t vcontrib = __riscv_vmerge_vvm_i32m1(vnegabs, vdiv, m_div, vl);
                vint64m2_t vcontrib64 = __riscv_vsext_vf2_i64m2(vcontrib, vl);
                vacc = __riscv_vadd_vv_i64m2(vacc, vcontrib64, vl);

                idx += (int)((size_t)stride * vl);
            }

            vint64m1_t vzero = __riscv_vmv_v_x_i64m1((int64_t)0, vlmax);
            vint64m1_t vsum = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero, vlmax);
            int64_t sum_scalar = 0;
            __riscv_vse64_v_i64m1(&sum_scalar, vsum, 1);
            acc += (long long)sum_scalar;
        }
    }

    *score = acc;
    return divisor_count;
}
