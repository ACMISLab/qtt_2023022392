/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0498
 * Dataset record id: teacher::codenet_0e8740dd3fc7abbc_variant_a::grounded_direct_v1
 * sample_id: codenet_0e8740dd3fc7abbc_variant_a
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
int collect_strided_top_values(const int *src, int n, int stride, int threshold,
                               int *top, int top_n, long long *sum_out) {
    if (sum_out) {
        *sum_out = 0;
    }
    if (!src || !top || !sum_out || n <= 0 || stride <= 0 || top_n <= 0) {
        return 0;
    }

    int used = 0;
    int i = 0;
    long long sum = 0;

    while (i < n) {
        int value = src[i * stride];

        if (value >= threshold) {
            sum += (long long)value;

            if (used < top_n) {
                int pos = used;
                while (pos > 0 && top[pos - 1] < value) {
                    top[pos] = top[pos - 1];
                    pos--;
                }
                top[pos] = value;
                used++;
            } else if (value > top[top_n - 1]) {
                int pos = top_n - 1;
                while (pos > 0 && top[pos - 1] < value) {
                    top[pos] = top[pos - 1];
                    pos--;
                }
                top[pos] = value;
            }
        }

        i++;
    }

    *sum_out = sum;
    return used;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int collect_strided_top_values(const int *src, int n, int stride, int threshold, int *top, int top_n, long long *sum_out)
{
    if (sum_out) {
        *sum_out = 0;
    }
    if (!src || !top || !sum_out || n <= 0 || stride <= 0 || top_n <= 0) {
        return 0;
    }

    int used = 0;
    long long sum = 0;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    {
        size_t vlmax = __riscv_vsetvl_e64m1((size_t)n);
        vint64m1_t vacc = __riscv_vmv_v_x_i64m1(0, vlmax);
        vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vlmax);

        for (int i = 0; i < n;) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));
            vint32mf2_t vsrc = __riscv_vlse32_v_i32mf2(src + (ptrdiff_t)i * (ptrdiff_t)stride, byte_stride, vl);
            vbool64_t m = __riscv_vmsge_vx_i32mf2_b64(vsrc, threshold, vl);
            vint64m1_t v64 = __riscv_vwadd_vx_i64m1(vsrc, 0, vl);
            vint64m1_t vadd = __riscv_vadd_vv_i64m1_m(m, vzero, v64, vl);
            vacc = __riscv_vadd_vv_i64m1(vacc, vadd, vl);
            i += (int)vl;
        }

        __riscv_vsetvl_e64m1(vlmax);
        vint64m1_t red = __riscv_vredsum_vs_i64m1_i64m1(vacc, __riscv_vmv_v_x_i64m1(0, vlmax), vlmax);
        size_t vl1 = __riscv_vsetvl_e64m1(1);
        int64_t out = 0;
        __riscv_vse64_v_i64m1(&out, red, vl1);
        sum = (long long)out;
    }

    for (int i = 0; i < n; ++i) {
        int value = src[(ptrdiff_t)i * (ptrdiff_t)stride];
        if (value >= threshold) {
            if (used < top_n) {
                int pos = used;
                while (pos > 0 && top[pos - 1] < value) {
                    top[pos] = top[pos - 1];
                    --pos;
                }
                top[pos] = value;
                ++used;
            } else if (value > top[top_n - 1]) {
                int pos = top_n - 1;
                while (pos > 0 && top[pos - 1] < value) {
                    top[pos] = top[pos - 1];
                    --pos;
                }
                top[pos] = value;
            }
        }
    }

    *sum_out = sum;
    return used;
}
