/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3131
 * Dataset record id: teacher::codenet_762d436172e137a4_variant_a::grounded_direct_v1
 * sample_id: codenet_762d436172e137a4_variant_a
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
long long build_stride_mod_profile(const int *src, int length, int n, int p, int r, int stride, int *falling, int *inv, int *inv_prefix, int *dst)
{
    if (src == 0 || falling == 0 || inv == 0 || inv_prefix == 0 || dst == 0) return -1;
    if (length <= 0 || p <= 1 || r < 0 || stride <= 0) return 0;

    int nmod = n % p;
    if (nmod < 0) nmod += p;
    falling[0] = nmod;
    inv[0] = 0;
    inv_prefix[0] = 1 % p;

    if (r >= 1) {
        int t = (n - 1) % p;
        if (t < 0) t += p;
        falling[1] = (int)((long long)falling[0] * t % p);
        inv[1] = 1;
        inv_prefix[1] = 1 % p;
    }

    for (int i = 2; i <= r; ++i) {
        int t = (n - i) % p;
        if (t < 0) t += p;
        falling[i] = (int)((long long)falling[i - 1] * t % p);
        inv[i] = p - (int)((long long)inv[p % i] * (p / i) % p);
        if (inv[i] == p) inv[i] = 0;
        inv_prefix[i] = (int)((long long)inv_prefix[i - 1] * inv[i] % p);
    }

    long long reduction = 0;
    int block = 0;
    int span = r + 1;

    for (int i = 0; i < length; ++i) {
        const int *cur = src + i;
        int x = *cur % p;
        if (x < 0) x += p;

        if (i % stride == 0) {
            int idx = block % span;
            int val = (int)((long long)x * falling[idx] % p);
            if (block & 1) val = (val + p - inv_prefix[idx]) % p;
            else val = (val + inv_prefix[idx]) % p;
            dst[i] = val;
            ++block;
        } else {
            int prev = dst[i - 1];
            if (x >= prev) dst[i] = prev + (x - prev) / 2;
            else dst[i] = prev - (prev - x) / 2;
        }

        if (dst[i] >= x) reduction += (long long)(dst[i] - x);
        else reduction += (long long)(x - dst[i]);
    }

    return reduction;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long build_stride_mod_profile(const int *src, int length, int n, int p, int r, int stride, int *falling, int *inv, int *inv_prefix, int *dst)
{
    if (src == 0 || falling == 0 || inv == 0 || inv_prefix == 0 || dst == 0)
        return -1;
    if (length <= 0 || p <= 1 || r < 0 || stride <= 0)
        return 0;

    int nmod = n % p;
    if (nmod < 0)
        nmod += p;
    falling[0] = nmod;
    inv[0] = 0;
    inv_prefix[0] = 1 % p;

    if (r >= 1) {
        int t = (n - 1) % p;
        if (t < 0)
            t += p;
        falling[1] = (int)((long long)falling[0] * t % p);
        inv[1] = 1;
        inv_prefix[1] = 1 % p;
    }

    for (int i = 2; i <= r; ++i) {
        int t = (n - i) % p;
        if (t < 0)
            t += p;
        falling[i] = (int)((long long)falling[i - 1] * t % p);
        inv[i] = p - (int)((long long)inv[p % i] * (p / i) % p);
        if (inv[i] == p)
            inv[i] = 0;
        inv_prefix[i] = (int)((long long)inv_prefix[i - 1] * inv[i] % p);
    }

    enum { BUF_ELEMS = 256 };
    int64_t diff_buf[BUF_ELEMS];
    int buf_count = 0;

    size_t vlmax = __riscv_vsetvl_e64m1((size_t)BUF_ELEMS);
    vint64m1_t vsum = __riscv_vmv_v_x_i64m1(0, vlmax);

    int block = 0;
    int span = r + 1;

    for (int i = 0; i < length; ++i) {
        int x = src[i] % p;
        if (x < 0)
            x += p;

        if (i % stride == 0) {
            int idx = block % span;
            int val = (int)((long long)x * falling[idx] % p);
            if (block & 1)
                val = (val + p - inv_prefix[idx]) % p;
            else
                val = (val + inv_prefix[idx]) % p;
            dst[i] = val;
            ++block;
        } else {
            int prev = dst[i - 1];
            if (x >= prev)
                dst[i] = prev + (x - prev) / 2;
            else
                dst[i] = prev - (prev - x) / 2;
        }

        int delta = dst[i] - x;
        if (delta < 0)
            delta = -delta;
        diff_buf[buf_count++] = (int64_t)delta;

        if (buf_count == BUF_ELEMS) {
            int j = 0;
            while (j < BUF_ELEMS) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)(BUF_ELEMS - j));
                vint64m1_t vdiff = __riscv_vle64_v_i64m1(diff_buf + j, vl);
                vsum = __riscv_vadd_vv_i64m1(vsum, vdiff, vl);
                j += (int)vl;
            }
            buf_count = 0;
        }
    }

    if (buf_count) {
        int j = 0;
        while (j < buf_count) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(buf_count - j));
            vint64m1_t vdiff = __riscv_vle64_v_i64m1(diff_buf + j, vl);
            vsum = __riscv_vadd_vv_i64m1(vsum, vdiff, vl);
            j += (int)vl;
        }
    }

    __riscv_vsetvl_e64m1(vlmax);
    vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vlmax);
    vint64m1_t vred = __riscv_vredsum_vs_i64m1_i64m1(vsum, vzero, vlmax);

    int64_t reduction = 0;
    __riscv_vse64_v_i64m1(&reduction, vred, 1);
    return (long long)reduction;
}
