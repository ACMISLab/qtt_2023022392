/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1724
 * Dataset record id: teacher::codenet_3d971b28fa8ec19a_simple_seed::grounded_direct_v1
 * sample_id: codenet_3d971b28fa8ec19a_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
void setinv(int sz, int mod, long long *fact, long long *inv) {
    fact[0] = 1 % mod;
    inv[0] = 1 % mod;
    for (int i = 1; i <= sz; ++i) {
        fact[i] = (fact[i - 1] * i) % mod;
        long long base = fact[i];
        long long exp = (long long)mod - 2;
        long long res = 1 % mod;
        while (exp > 0) {
            if (exp & 1LL) {
                res = (res * base) % mod;
            }
            base = (base * base) % mod;
            exp >>= 1;
        }
        inv[i] = res;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void setinv(int sz, int mod, long long *fact, long long *inv)
{
    const long long modll = (long long)mod;
    const long long one = 1 % mod;

    fact[0] = one;
    inv[0] = one;

    if (sz <= 0) {
        return;
    }

    const long long exp0 = modll - 2;
    const int BLOCK = 64;

    int i = 1;
    while (i <= sz) {
        int blk_len = sz - i + 1;
        if (blk_len > BLOCK) {
            blk_len = BLOCK;
        }

        int64_t fact_buf[64];

        long long fact_prev = fact[i - 1];
        for (int j = 0; j < blk_len; ++j) {
            int idx = i + j;
            fact_prev = (fact_prev * (long long)idx) % modll;
            fact_buf[j] = (int64_t)fact_prev;
            fact[idx] = fact_prev;
        }

        if (exp0 > 0) {
            int off = 0;
            while (off < blk_len) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)(blk_len - off));
                vint64m1_t base = __riscv_vle64_v_i64m1((const int64_t *)(fact_buf + off), vl);
                vint64m1_t res = __riscv_vmv_v_x_i64m1((int64_t)one, vl);

                long long exp = exp0;
                while (exp > 0) {
                    if (exp & 1LL) {
                        vint64m1_t prod = __riscv_vmul_vv_i64m1(res, base, vl);
                        res = __riscv_vrem_vx_i64m1(prod, (int64_t)modll, vl);
                    }
                    vint64m1_t sq = __riscv_vmul_vv_i64m1(base, base, vl);
                    base = __riscv_vrem_vx_i64m1(sq, (int64_t)modll, vl);
                    exp >>= 1;
                }

                __riscv_vse64_v_i64m1((int64_t *)(inv + (i + off)), res, vl);
                off += (int)vl;
            }
        } else {
            for (int j = 0; j < blk_len; ++j) {
                inv[i + j] = one;
            }
        }

        i += blk_len;
    }
}
