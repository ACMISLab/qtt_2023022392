/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2123
 * Dataset record id: teacher::codenet_4cca980fa47701b0_variant_a::grounded_direct_v1
 * sample_id: codenet_4cca980fa47701b0_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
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
int odd_even_balance_stride_reduce(int *arr, int n, int stride, int gap_limit, long long *sum_out) {
    if (arr == 0 || sum_out == 0 || n <= 0) {
        return -1;
    }

    if (stride <= 0) {
        stride = 1;
    }

    int limit = gap_limit;
    if (limit < 0) {
        limit = -limit;
    }

    int pass = 0;
    int changed = 1;
    int max_passes = (n > 1) ? n : 1;

    while (changed && pass < max_passes) {
        changed = 0;

        for (int i = 1; i + 1 < n; i += 2) {
            int left = arr[i];
            int right = arr[i + 1];
            int diff = left - right;

            if (diff > limit) {
                int move = (diff - limit + 1) / 2;
                arr[i] = left - move;
                arr[i + 1] = right + move;
                changed = 1;
            } else if (-diff > limit) {
                int move = ((-diff) - limit + 1) / 2;
                arr[i] = left + move;
                arr[i + 1] = right - move;
                changed = 1;
            }
        }

        for (int i = 0; i + 1 < n; i += 2) {
            int left = arr[i];
            int right = arr[i + 1];
            int diff = left - right;

            if (diff > limit) {
                int move = (diff - limit + 1) / 2;
                arr[i] = left - move;
                arr[i + 1] = right + move;
                changed = 1;
            } else if (-diff > limit) {
                int move = ((-diff) - limit + 1) / 2;
                arr[i] = left + move;
                arr[i + 1] = right - move;
                changed = 1;
            }
        }

        pass++;
    }

    long long acc = 0;
    long long threshold = (long long)limit * 2;

    for (int i = 0; i < n; i += stride) {
        long long v = arr[i];
        acc += (v >= 0) ? v : -v;

        if (v > threshold) {
            arr[i] = (int)(v - limit);
        } else if (v < -threshold) {
            arr[i] = (int)(v + limit);
        }
    }

    *sum_out = acc;
    return pass;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int odd_even_balance_stride_reduce(int *arr, int n, int stride, int gap_limit, long long *sum_out)
{
    if (arr == 0 || sum_out == 0 || n <= 0) {
        return -1;
    }

    if (stride <= 0) {
        stride = 1;
    }

    int limit = gap_limit;
    if (limit < 0) {
        limit = -limit;
    }

    int pass = 0;
    int changed = 1;
    int max_passes = (n > 1) ? n : 1;

    while (changed && pass < max_passes) {
        changed = 0;

        for (int i = 1; i + 1 < n; i += 2) {
            int left = arr[i];
            int right = arr[i + 1];
            int diff = left - right;

            if (diff > limit) {
                int move = (diff - limit + 1) / 2;
                arr[i] = left - move;
                arr[i + 1] = right + move;
                changed = 1;
            } else if (-diff > limit) {
                int move = ((-diff) - limit + 1) / 2;
                arr[i] = left + move;
                arr[i + 1] = right - move;
                changed = 1;
            }
        }

        for (int i = 0; i + 1 < n; i += 2) {
            int left = arr[i];
            int right = arr[i + 1];
            int diff = left - right;

            if (diff > limit) {
                int move = (diff - limit + 1) / 2;
                arr[i] = left - move;
                arr[i + 1] = right + move;
                changed = 1;
            } else if (-diff > limit) {
                int move = ((-diff) - limit + 1) / 2;
                arr[i] = left + move;
                arr[i + 1] = right - move;
                changed = 1;
            }
        }

        pass++;
    }

    long long threshold = (long long)limit * 2;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    int total = ((n - 1) / stride) + 1;
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)total);
    vuint64m2_t vacc = __riscv_vmv_v_x_u64m2(0, vlmax);

    for (int i = 0; i < n; ) {
        int remaining = ((n - 1 - i) / stride) + 1;
        size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);

        vint32m1_t v = __riscv_vlse32_v_i32m1(arr + i, byte_stride, vl);

        vint32m1_t sign = __riscv_vsra_vx_i32m1(v, 31, vl);
        vint32m1_t abs_i =
            __riscv_vsub_vv_i32m1(__riscv_vxor_vv_i32m1(v, sign, vl), sign, vl);
        vuint32m1_t abs_u = __riscv_vreinterpret_v_i32m1_u32m1(abs_i);
        vuint64m2_t abs64 = __riscv_vwaddu_vx_u64m2(abs_u, 0u, vl);
        vacc = __riscv_vadd_vv_u64m2(vacc, abs64, vl);

        vint64m2_t v64 = __riscv_vwadd_vx_i64m2(v, 0, vl);
        vbool32_t m_hi = __riscv_vmsgt_vx_i64m2_b32(v64, threshold, vl);
        vbool32_t m_lo = __riscv_vmslt_vx_i64m2_b32(v64, -threshold, vl);
        v = __riscv_vsub_vx_i32m1_m(m_hi, v, limit, vl);
        v = __riscv_vadd_vx_i32m1_m(m_lo, v, limit, vl);
        __riscv_vsse32_v_i32m1(arr + i, byte_stride, v, vl);

        i += (int)vl * stride;
    }

    __riscv_vsetvl_e64m2(vlmax);
    vuint64m1_t vzero = __riscv_vmv_v_x_u64m1(0, 1);
    vuint64m1_t vsum = __riscv_vredsum_vs_u64m2_u64m1(vacc, vzero, vlmax);
    *sum_out = (long long)__riscv_vmv_x_s_u64m1_u64(vsum);
    return pass;
}
