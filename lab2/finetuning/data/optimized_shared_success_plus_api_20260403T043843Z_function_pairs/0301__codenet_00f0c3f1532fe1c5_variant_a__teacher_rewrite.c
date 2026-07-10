/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0301
 * Dataset record id: teacher::codenet_00f0c3f1532fe1c5_variant_a::grounded_direct_v1
 * sample_id: codenet_00f0c3f1532fe1c5_variant_a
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
int build_prime_mask_stride_reduce(const int *data, int n, int step, unsigned char *mask, long long *out_total) {
    if (data == 0 || mask == 0 || out_total == 0 || n <= 1) {
        return 0;
    }

    if (step <= 0) {
        step = 1;
    }
    if (step >= n) {
        step %= n;
        if (step == 0) {
            step = 1;
        }
    }

    for (int i = 0; i < n; ++i) {
        mask[i] = (i >= 2) ? 1u : 0u;
    }
    for (int i = 4; i < n; i += 2) {
        mask[i] = 0u;
    }
    for (int p = 3; p * p < n; p += 2) {
        if (mask[p]) {
            int jump = p << 1;
            for (int j = p * p; j < n; j += jump) {
                mask[j] = 0u;
            }
        }
    }

    long long total = 0;
    int chosen = 0;
    int pos = 0;

    for (int i = 2; i < n; ++i) {
        pos += step;
        if (pos >= n) {
            pos -= n;
        }

        int v = *(data + pos);
        if (mask[i]) {
            if ((v & 1) != 0) {
                total += (long long)v * (long long)(i - 1);
            } else {
                total += (long long)v;
            }
            ++chosen;
        } else if ((i % step) == 0) {
            total -= (long long)(v / 2);
        }
    }

    *out_total = total;
    return chosen;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_prime_mask_stride_reduce(const int *data, int n, int step, unsigned char *mask, long long *out_total)
{
    if (data == 0 || mask == 0 || out_total == 0 || n <= 1) {
        return 0;
    }

    if (step <= 0) {
        step = 1;
    }
    if (step >= n) {
        step %= n;
        if (step == 0) {
            step = 1;
        }
    }

    for (int i = 0; i < n; ++i) {
        mask[i] = (i >= 2) ? 1u : 0u;
    }
    for (int i = 4; i < n; i += 2) {
        mask[i] = 0u;
    }
    for (int p = 3; p * p < n; p += 2) {
        if (mask[p]) {
            int jump = p << 1;
            for (int j = p * p; j < n; j += jump) {
                mask[j] = 0u;
            }
        }
    }

    long long total = 0;
    int chosen = 0;
    int pos = 0;

    int64_t contrib_buf[256];
    int contrib_count = 0;

    for (int i = 2; i < n; ++i) {
        pos += step;
        if (pos >= n) {
            pos -= n;
        }

        int v = *(data + pos);
        long long delta = 0;

        if (mask[i]) {
            if ((v & 1) != 0) {
                delta = (long long)v * (long long)(i - 1);
            } else {
                delta = (long long)v;
            }
            ++chosen;
        } else if ((i % step) == 0) {
            delta = -(long long)(v / 2);
        }

        contrib_buf[contrib_count++] = (int64_t)delta;

        if (contrib_count == (int)(sizeof(contrib_buf) / sizeof(contrib_buf[0]))) {
            size_t remaining = (size_t)contrib_count;
            const int64_t *buf_ptr = contrib_buf;
            size_t vlmax = __riscv_vsetvl_e64m1(remaining);
            vint64m1_t vacc = __riscv_vmv_v_x_i64m1(0, vlmax);

            while (remaining > 0) {
                size_t vl = __riscv_vsetvl_e64m1(remaining);
                vint64m1_t vdelta = __riscv_vle64_v_i64m1(buf_ptr, vl);
                vacc = __riscv_vadd_vv_i64m1(vacc, vdelta, vl);
                buf_ptr += vl;
                remaining -= vl;
            }

            vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vlmax);
            vint64m1_t vsum = __riscv_vredsum_vs_i64m1_i64m1(vacc, vzero, vlmax);
            total += (long long)__riscv_vmv_x_s_i64m1_i64(vsum);
            contrib_count = 0;
        }
    }

    if (contrib_count > 0) {
        size_t remaining = (size_t)contrib_count;
        const int64_t *buf_ptr = contrib_buf;
        size_t vlmax = __riscv_vsetvl_e64m1(remaining);
        vint64m1_t vacc = __riscv_vmv_v_x_i64m1(0, vlmax);

        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e64m1(remaining);
            vint64m1_t vdelta = __riscv_vle64_v_i64m1(buf_ptr, vl);
            vacc = __riscv_vadd_vv_i64m1(vacc, vdelta, vl);
            buf_ptr += vl;
            remaining -= vl;
        }

        vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vlmax);
        vint64m1_t vsum = __riscv_vredsum_vs_i64m1_i64m1(vacc, vzero, vlmax);
        total += (long long)__riscv_vmv_x_s_i64m1_i64(vsum);
    }

    *out_total = total;
    return chosen;
}
