/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3195
 * Dataset record id: teacher::codenet_790951ca37303d06_variant_a::grounded_direct_v1
 * sample_id: codenet_790951ca37303d06_variant_a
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
long long prime_stride_conditional_reduce(
    int max_n,
    const int *samples,
    int sample_len,
    int stride,
    int threshold,
    unsigned char *prime_flags,
    int *prime_prefix
) {
    if (max_n < 0 || sample_len <= 0 || stride <= 0 ||
        samples == 0 || prime_flags == 0 || prime_prefix == 0) {
        return 0;
    }

    prime_flags[0] = 0;
    prime_prefix[0] = 0;
    if (max_n >= 1) {
        prime_flags[1] = 0;
        prime_prefix[1] = 0;
    }

    for (int i = 2; i <= max_n; ++i) {
        prime_flags[i] = 1;
        prime_prefix[i] = 0;
    }

    for (int i = 2; (long long)i * i <= max_n; ++i) {
        if (prime_flags[i]) {
            for (int j = i * i; j <= max_n; j += i) {
                prime_flags[j] = 0;
            }
        }
    }

    long long total = 0;
    int cursor = 0;
    for (int i = 2; i <= max_n; ++i) {
        prime_prefix[i] = prime_prefix[i - 1];
        if (prime_flags[i]) {
            int v = *(samples + cursor);
            if (v >= threshold) {
                total += (long long)v * i;
                prime_prefix[i] += 1;
            } else {
                total -= (long long)(threshold - v);
            }

            cursor += stride;
            while (cursor >= sample_len) {
                cursor -= sample_len;
            }
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long prime_stride_conditional_reduce(int max_n, const int *samples, int sample_len, int stride, int threshold, unsigned char *prime_flags, int *prime_prefix)
{
    if (max_n < 0 || sample_len <= 0 || stride <= 0 ||
        samples == 0 || prime_flags == 0 || prime_prefix == 0) {
        return 0;
    }

    prime_flags[0] = 0;
    prime_prefix[0] = 0;
    if (max_n >= 1) {
        prime_flags[1] = 0;
        prime_prefix[1] = 0;
    }

    for (int i = 2; i <= max_n; ++i) {
        prime_flags[i] = 1;
        prime_prefix[i] = 0;
    }

    for (int i = 2; (long long)i * i <= max_n; ++i) {
        if (prime_flags[i]) {
            for (int j = i * i; j <= max_n; j += i) {
                prime_flags[j] = 0;
            }
        }
    }

    int64_t samples64[sample_len];
    for (int i = 0; i < sample_len; ++i) {
        samples64[i] = (int64_t)samples[i];
    }

    int prime_indices_count = 0;
    int64_t prime_indices[max_n + 1];
    int prefix_acc = 0;
    int cursor = 0;
    for (int i = 2; i <= max_n; ++i) {
        if (prime_flags[i]) {
            prime_indices[prime_indices_count++] = (int64_t)i;
            int v = samples[cursor];
            if (v >= threshold) {
                prefix_acc += 1;
            }
            cursor += stride;
            while (cursor >= sample_len) {
                cursor -= sample_len;
            }
        }
        prime_prefix[i] = prefix_acc;
    }

    if (prime_indices_count == 0) {
        return 0;
    }

    size_t vlmax = __riscv_vsetvl_e64m1((size_t)prime_indices_count);
    vint64m1_t vacc = __riscv_vmv_v_x_i64m1(0, vlmax);

    int k = 0;
    cursor = 0;
    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int64_t);
    while (k < prime_indices_count) {
        int run_len = (sample_len - 1 - cursor) / stride + 1;
        int remain = prime_indices_count - k;
        int take = run_len < remain ? run_len : remain;

        int processed = 0;
        while (processed < take) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(take - processed));
            const int64_t *base = samples64 + cursor + (long long)processed * stride;

            vint64m1_t vs = __riscv_vlse64_v_i64m1(base, byte_stride, vl);
            vint64m1_t vi = __riscv_vle64_v_i64m1(prime_indices + k + processed, vl);

            vint64m1_t vshift = __riscv_vadd_vx_i64m1(vs, -(int64_t)threshold, vl);
            vint64m1_t vprod = __riscv_vmul_vv_i64m1(vs, vi, vl);
            vbool64_t m_ge = __riscv_vmsge_vx_i64m1_b64(vshift, 0, vl);

            vint64m1_t vdiff = __riscv_vsub_vv_i64m1(vprod, vshift, vl);
            vint64m1_t vcontrib = __riscv_vadd_vv_i64m1_m(m_ge, vshift, vdiff, vl);
            vacc = __riscv_vadd_vv_i64m1(vacc, vcontrib, vl);

            processed += (int)vl;
        }

        k += take;
        cursor += take * stride;
        while (cursor >= sample_len) {
            cursor -= sample_len;
        }
    }

    vint64m1_t vred = __riscv_vredsum_vs_i64m1_i64m1(vacc, __riscv_vmv_v_x_i64m1(0, vlmax), vlmax);
    long long total = (long long)__riscv_vmv_x_s_i64m1_i64(vred);
    return total;
}
