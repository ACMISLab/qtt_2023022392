/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6505
 * Dataset record id: teacher::codenet_1a92cc3ac60731d3_variant_a::invalid_symbol_blacklist_retry_v1
 * sample_id: codenet_1a92cc3ac60731d3_variant_a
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
long long stride_gcd_reduce_and_update(long long *arr, int n, int stride, long long trigger) {
    if (arr == 0 || n <= 0 || stride <= 0) {
        return 0;
    }
    if (trigger < 0) {
        trigger = -trigger;
    }

    int i = 0;
    long long g = 0;
    while (i < n) {
        long long v = arr[i];
        if (v < 0) {
            v = -v;
        }

        if (v != 0) {
            if (g == 0) {
                g = v;
            } else {
                long long a = g;
                long long b = v;
                while (b != 0) {
                    long long r = a % b;
                    a = b;
                    b = r;
                }
                g = a;
            }

            if (g != 0) {
                if (arr[i] > trigger) {
                    arr[i] -= g;
                } else if (arr[i] < -trigger) {
                    arr[i] += g;
                }
            }
        }

        i += stride;
    }

    return g;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long stride_gcd_reduce_and_update(long long *arr, int n, int stride, long long trigger)
{
    if (arr == 0 || n <= 0 || stride <= 0) {
        return 0;
    }
    if (trigger < 0) {
        trigger = -trigger;
    }

    long long g = 0;
    int i = 0;

    for (; i < n; i += stride) {
        long long cur = arr[i];
        long long v = cur;
        if (v < 0) {
            v = -v;
        }

        if (v != 0) {
            if (g == 0) {
                g = v;
            } else {
                long long a = g;
                long long b = v;
                while (b != 0) {
                    long long r = a % b;
                    a = b;
                    b = r;
                }
                g = a;
            }

            if (cur > trigger) {
                cur -= g;
                arr[i] = cur;
            } else if (cur < -trigger) {
                cur += g;
                arr[i] = cur;
            }
        }

        if (g == 1) {
            i += stride;
            break;
        }
    }

    if (g == 1) {
        const long long neg_trigger = -trigger;
        const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(long long);

        while (i < n) {
            int remaining = ((n - 1 - i) / stride) + 1;
            size_t vl = __riscv_vsetvl_e64m1((size_t)remaining);

            vint64m1_t vcur = __riscv_vlse64_v_i64m1((const int64_t *)(arr + i), byte_stride, vl);
            vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vl);

            vbool64_t m_neg = __riscv_vmslt_vx_i64m1_b64(vcur, 0, vl);
            vint64m1_t vneg = __riscv_vsub_vv_i64m1(vzero, vcur, vl);
            vint64m1_t vabs = __riscv_vmerge_vvm_i64m1(vcur, vneg, m_neg, vl);
            vbool64_t m_nz = __riscv_vmsne_vx_i64m1_b64(vabs, 0, vl);

            vbool64_t m_gt = __riscv_vmsgt_vx_i64m1_b64(vcur, trigger, vl);
            vbool64_t m_lt = __riscv_vmslt_vx_i64m1_b64(vcur, neg_trigger, vl);

            m_gt = __riscv_vmand_mm_b64(m_gt, m_nz, vl);
            m_lt = __riscv_vmand_mm_b64(m_lt, m_nz, vl);

            vint64m1_t vminus = __riscv_vsub_vx_i64m1(vcur, 1, vl);
            vint64m1_t vplus = __riscv_vadd_vx_i64m1(vcur, 1, vl);

            vint64m1_t vout = __riscv_vmerge_vvm_i64m1(vcur, vminus, m_gt, vl);
            vout = __riscv_vmerge_vvm_i64m1(vout, vplus, m_lt, vl);

            __riscv_vsse64_v_i64m1((int64_t *)(arr + i), byte_stride, vout, vl);
            i += (int)(vl * (size_t)stride);
        }
    }

    return g;
}
