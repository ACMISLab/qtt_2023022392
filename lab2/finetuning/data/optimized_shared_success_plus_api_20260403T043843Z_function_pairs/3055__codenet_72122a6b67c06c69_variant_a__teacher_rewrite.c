/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3055
 * Dataset record id: teacher::codenet_72122a6b67c06c69_variant_a::grounded_direct_v1
 * sample_id: codenet_72122a6b67c06c69_variant_a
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
int stabilize_stride_window(int *a, int n, int stride, int threshold) {
    if (a == 0 || n <= 0 || stride <= 0 || threshold < 0) {
        return 0;
    }

    for (int pass = 0; pass < 3; ++pass) {
        for (int i = 0; i + stride < n; i += stride) {
            int *p = a + i;
            int *q = a + i + stride;
            int left = *p;
            int right = *q;
            int diff = left - right;

            if (diff > threshold) {
                int move = (diff - threshold) / 2;
                *p -= move;
                *q += move;
            } else if (diff < -threshold) {
                int move = (-diff - threshold) / 2;
                *p += move;
                *q -= move;
            }
        }
    }

    int sum = 0;
    for (int i = 0; i < n; i += stride) {
        if (a[i] > 0) {
            sum += a[i];
        }
    }

    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stabilize_stride_window(int *a, int n, int stride, int threshold)
{
    if (a == 0 || n <= 0 || stride <= 0 || threshold < 0) {
        return 0;
    }

    for (int pass = 0; pass < 3; ++pass) {
        for (int i = 0; i + stride < n; i += stride) {
            int *p = a + i;
            int *q = p + stride;
            int left = *p;
            int right = *q;
            int diff = left - right;

            if (diff > threshold) {
                int move = (diff - threshold) / 2;
                *p = left - move;
                *q = right + move;
            } else if (diff < -threshold) {
                int move = (-diff - threshold) / 2;
                *p = left + move;
                *q = right - move;
            }
        }
    }

    int sample_count = (n + stride - 1) / stride;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    int sum = 0;
    int idx = 0;
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)sample_count);
    if (vlmax != 0) {
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

        while (idx + (int)vlmax <= sample_count) {
            vint32m1_t va = __riscv_vlse32_v_i32m1((const int32_t *)(a + idx * stride), byte_stride, vlmax);
            va = __riscv_vmax_vx_i32m1(va, 0, vlmax);
            vacc = __riscv_vadd_vv_i32m1(vacc, va, vlmax);
            idx += (int)vlmax;
        }

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t vreduced = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
        sum = __riscv_vmv_x_s_i32m1_i32(vreduced);
    }

    for (int i = idx; i < sample_count; ++i) {
        int v = a[i * stride];
        if (v > 0) {
            sum += v;
        }
    }

    return sum;
}
