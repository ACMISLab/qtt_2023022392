/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2583
 * Dataset record id: teacher::codenet_5d7121e8e7335a05_variant_a::grounded_direct_v1
 * sample_id: codenet_5d7121e8e7335a05_variant_a
 * split: train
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
int rebalance_strided_signal(int *a, int n, int passes, int stride)
{
    int pass;
    int i;
    long long checksum = 0;

    if (a == 0 || n <= 0 || passes <= 0) {
        return 0;
    }
    if (stride <= 0 || stride >= n) {
        stride = 1;
    }

    for (pass = 0; pass < passes; ++pass) {
        int offset = pass % stride;
        int threshold = 3 + (pass & 3);
        int last;

        if (offset >= n) {
            offset = 0;
        }

        for (i = offset + stride; i < n; i += stride) {
            int *left = a + i - stride;
            int *right = a + i;
            int diff = *right - *left;

            if (diff < 0) {
                int move = (-diff + 1) / 2;
                *left -= move;
                *right += move;
            } else if (diff > threshold) {
                int move = diff / 3;
                *left += move;
                *right -= move;
            }
        }

        last = offset + ((n - 1 - offset) / stride) * stride;
        for (i = last; i - stride >= offset; i -= stride) {
            int *right = a + i;
            int *left = right - stride;
            int diff = *right - *left;

            if (diff < -threshold) {
                int move = (-diff) / 3;
                *left -= move;
                *right += move;
            } else if (((i + pass) & 1) && diff > 1) {
                *right -= 1;
                *left += 1;
            }
        }
    }

    for (i = 0; i < n; ++i) {
        if (a[i] < 0) {
            a[i] = 0;
        }
        checksum += (long long)a[i] * (long long)((i % 5) + 1);
    }

    return (int)(checksum ^ (checksum >> 32));
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int rebalance_strided_signal(int *a, int n, int passes, int stride)
{
    int pass;
    int i;
    long long checksum = 0;

    if (a == 0 || n <= 0 || passes <= 0) {
        return 0;
    }
    if (stride <= 0 || stride >= n) {
        stride = 1;
    }

    for (pass = 0; pass < passes; ++pass) {
        int offset = pass % stride;
        int threshold = 3 + (pass & 3);
        int last;

        if (offset >= n) {
            offset = 0;
        }

        for (i = offset + stride; i < n; i += stride) {
            int *left = a + i - stride;
            int *right = a + i;
            int diff = *right - *left;

            if (diff < 0) {
                int move = (-diff + 1) / 2;
                *left -= move;
                *right += move;
            } else if (diff > threshold) {
                int move = diff / 3;
                *left += move;
                *right -= move;
            }
        }

        last = offset + ((n - 1 - offset) / stride) * stride;
        for (i = last; i - stride >= offset; i -= stride) {
            int *right = a + i;
            int *left = right - stride;
            int diff = *right - *left;

            if (diff < -threshold) {
                int move = (-diff) / 3;
                *left -= move;
                *right += move;
            } else if (((i + pass) & 1) && diff > 1) {
                *right -= 1;
                *left += 1;
            }
        }
    }

    {
        size_t vlmax = __riscv_vsetvlmax_e32m1();

        if (vlmax == 0) {
            for (i = 0; i < n; ++i) {
                if (a[i] < 0) {
                    a[i] = 0;
                }
                checksum += (long long)a[i] * (long long)((i % 5) + 1);
            }
        } else {
            const ptrdiff_t stride5_bytes = (ptrdiff_t)5 * (ptrdiff_t)sizeof(int);
            vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

            for (int r = 0; r < 5 && r < n; ++r) {
                size_t count = (size_t)((n - 1 - r) / 5) + 1u;
                size_t vec_cnt = (count / vlmax) * vlmax;
                vint32m1_t vw = __riscv_vmv_v_x_i32m1(r + 1, vlmax);

                for (size_t pos = 0; pos < vec_cnt; pos += vlmax) {
                    int32_t *base = (int32_t *)(a + (size_t)r + pos * 5u);
                    vint32m1_t v = __riscv_vlse32_v_i32m1((const int32_t *)base, stride5_bytes, vlmax);
                    v = __riscv_vmax_vx_i32m1(v, 0, vlmax);
                    __riscv_vsse32_v_i32m1(base, stride5_bytes, v, vlmax);

                    vint64m2_t prod = __riscv_vwmul_vv_i64m2(v, vw, vlmax);
                    vacc = __riscv_vadd_vv_i64m2(vacc, prod, vlmax);
                }

                for (size_t k = vec_cnt; k < count; ++k) {
                    size_t idx = (size_t)r + k * 5u;
                    int val = a[idx];
                    if (val < 0) {
                        val = 0;
                        a[idx] = 0;
                    }
                    checksum += (long long)val * (long long)(r + 1);
                }
            }

            vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, 1);
            vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero, vlmax);
            checksum += (long long)__riscv_vmv_x_s_i64m1_i64(vred);
        }
    }

    return (int)(checksum ^ (checksum >> 32));
}
