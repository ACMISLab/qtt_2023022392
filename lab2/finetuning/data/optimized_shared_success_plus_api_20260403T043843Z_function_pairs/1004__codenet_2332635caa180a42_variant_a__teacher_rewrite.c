/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1004
 * Dataset record id: teacher::codenet_2332635caa180a42_variant_a::grounded_direct_v1
 * sample_id: codenet_2332635caa180a42_variant_a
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
long long regularize_stride_signal(int *arr, int n, int gap, int max_step, int min_value)
{
    if (arr == 0 || n <= 0) {
        return 0;
    }
    if (gap <= 0) {
        gap = 1;
    }
    if (max_step < 0) {
        max_step = -max_step;
    }

    long long total = 0;

    for (int lane = 0; lane < gap && lane < n; ++lane) {
        int prev = arr[lane];
        if (prev < min_value) {
            prev = min_value;
            arr[lane] = prev;
        }
        total += prev;

        for (int idx = lane + gap; idx < n; idx += gap) {
            int cur = arr[idx];

            if (cur > prev + max_step) {
                cur = prev + max_step;
            } else if (cur < prev - max_step) {
                cur = prev - max_step;
            }

            if (cur < min_value) {
                cur = min_value;
            }

            arr[idx] = cur;
            prev = cur;
            total += cur;
        }
    }

    for (int i = 1; i < n; ++i) {
        int diff = arr[i] - arr[i - 1];
        if (diff < 0) {
            total -= diff;
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long regularize_stride_signal(int *arr, int n, int gap, int max_step, int min_value)
{
    if (arr == 0 || n <= 0) {
        return 0;
    }
    if (gap <= 0) {
        gap = 1;
    }
    if (max_step < 0) {
        max_step = -max_step;
    }

    for (int lane = 0; lane < gap && lane < n; ++lane) {
        int prev = arr[lane];
        if (prev < min_value) {
            prev = min_value;
            arr[lane] = prev;
        }

        for (int idx = lane + gap; idx < n; idx += gap) {
            int cur = arr[idx];

            if (cur > prev + max_step) {
                cur = prev + max_step;
            } else if (cur < prev - max_step) {
                cur = prev - max_step;
            }

            if (cur < min_value) {
                cur = min_value;
            }

            arr[idx] = cur;
            prev = cur;
        }
    }

    long long head = (long long)arr[0];
    size_t vlmax = __riscv_vsetvl_e64m1((size_t)-1);
    vint64m1_t vacc = __riscv_vmv_v_x_i64m1(0, vlmax);

    int i = 1;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32mf2((size_t)(n - i));

        const int *p = arr + i;
        vint32mf2_t vcur = __riscv_vle32_v_i32mf2((const int32_t *)p, vl);
        vint32mf2_t vprev = __riscv_vle32_v_i32mf2((const int32_t *)(p - 1), vl);

        vint64m1_t cur64 = __riscv_vwadd_vx_i64m1(vcur, 0, vl);
        vacc = __riscv_vadd_vv_i64m1(vacc, cur64, vl);

        vint32mf2_t diff = __riscv_vsub_vv_i32mf2(vcur, vprev, vl);
        vbool64_t mneg = __riscv_vmslt_vx_i32mf2_b64(diff, 0, vl);
        vint32mf2_t negdiff32 = __riscv_vsub_vv_i32mf2(vprev, vcur, vl);
        vint64m1_t negdiff64 = __riscv_vwadd_vx_i64m1(negdiff32, 0, vl);
        vacc = __riscv_vadd_vv_i64m1_m(mneg, vacc, negdiff64, vl);

        i += (int)vl;
    }

    vint64m1_t zero = __riscv_vmv_v_x_i64m1(0, vlmax);
    vint64m1_t reduced = __riscv_vredsum_vs_i64m1_i64m1(vacc, zero, vlmax);
    int64_t sum_lane[1];
    __riscv_vse64_v_i64m1(sum_lane, reduced, 1);
    return head + (long long)sum_lane[0];
}
