/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6826
 * Dataset record id: teacher::codenet_5fddc791147dfca2_variant_a::grounded_direct_v1
 * sample_id: codenet_5fddc791147dfca2_variant_a
 * split: val
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
long long stride_conditional_reorder(int *a, int n, int stride, int bias)
{
    if (a == 0 || n <= 0) {
        return 0;
    }

    if (stride < 0) {
        stride = -stride;
    }
    stride %= n;
    if (stride == 0) {
        stride = 1;
    }

    int offset = bias % n;
    if (offset < 0) {
        offset += n;
    }

    int band = bias;
    if (band < 0) {
        band = -band;
    }

    long long sum = 0;
    for (int i = 0; i < n; ++i) {
        int j = (i + offset) % n;
        int k = (int)(((long long)i * stride + offset) % n);

        int x = a[j];
        int y = a[k];

        if (x > y + band) {
            a[j] = x - ((x - y) >> 1);
        } else if (y > x + band) {
            a[j] = x + ((y - x + 1) >> 1);
        } else {
            a[j] = x + ((y - x) >> 2);
        }

        if ((i & 1) == 0 && j != k) {
            int t = a[j];
            a[j] = a[k];
            a[k] = t;
        }

        sum += a[j];
    }

    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long stride_conditional_reorder(int *a, int n, int stride, int bias)
{
    if (a == 0 || n <= 0) {
        return 0;
    }

    if (stride < 0) {
        stride = -stride;
    }
    stride %= n;
    if (stride == 0) {
        stride = 1;
    }

    int offset = bias % n;
    if (offset < 0) {
        offset += n;
    }

    int band = bias;
    if (band < 0) {
        band = -band;
    }

    if (stride == 1) {
        int i = 0;
        size_t vlmax64 = __riscv_vsetvl_e64m2((size_t)n);
        vint64m2_t vsum = __riscv_vmv_v_x_i64m2(0, vlmax64);

        while (i < n) {
            size_t remain = (size_t)(n - i);
            size_t vl = __riscv_vsetvl_e64m2(remain);
            vl = __riscv_vsetvl_e32m1(vl);

            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(a + i), vl);
            __riscv_vsetvl_e64m2(vl);
            vint64m2_t v64 = __riscv_vwcvt_x_x_v_i64m2(v, vl);
            vsum = __riscv_vadd_vv_i64m2(vsum, v64, vl);

            i += (int)vl;
        }

        __riscv_vsetvl_e64m2(vlmax64);
        vint64m1_t red = __riscv_vredsum_vs_i64m2_i64m1(vsum, __riscv_vmv_v_x_i64m1(0, 1), vlmax64);
        return (long long)__riscv_vmv_x_s_i64m1_i64(red);
    }

    long long sum = 0;
    for (int i = 0; i < n; ++i) {
        int j = (i + offset) % n;
        int k = (int)(((long long)i * stride + offset) % n);

        int x = a[j];
        int y = a[k];

        if (x > y + band) {
            a[j] = x - ((x - y) >> 1);
        } else if (y > x + band) {
            a[j] = x + ((y - x + 1) >> 1);
        } else {
            a[j] = x + ((y - x) >> 2);
        }

        if ((i & 1) == 0 && j != k) {
            int t = a[j];
            a[j] = a[k];
            a[k] = t;
        }

        sum += a[j];
    }

    return sum;
}
