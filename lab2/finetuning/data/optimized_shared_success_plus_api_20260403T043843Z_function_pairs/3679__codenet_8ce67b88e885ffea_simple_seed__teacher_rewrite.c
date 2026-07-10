/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3679
 * Dataset record id: teacher::codenet_8ce67b88e885ffea_simple_seed::grounded_direct_v1
 * sample_id: codenet_8ce67b88e885ffea_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
 * profile_bucket: vec1d_fp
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
void codenet_simple_seed_fp_v1_simple_seed(float *restrict out, const float *restrict in, int n, long long k)
{
    long double powl(long double, long double);

    int idx = 0;
    while (idx < n) {
        int cnt = 0;
        long long p = (long long)(idx + 1);
        while (p < k) {
            p *= 2;
            cnt++;
        }
        long double d = powl((long double)0.5, (long double)cnt);
        out[idx] = (float)((long double)in[idx] * d);
        idx++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void codenet_simple_seed_fp_v1_simple_seed(float *restrict out, const float *restrict in, int n, long long k)
{
    if (n <= 0) return;

    int idx = 0;

    if (k <= 1) {
        while (idx < n) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - idx));
            vfloat32m1_t vx = __riscv_vle32_v_f32m1(in + idx, vl);
            __riscv_vse32_v_f32m1(out + idx, vx, vl);
            idx += (int)vl;
        }
        return;
    }

    const unsigned long long kk = (unsigned long long)k;

    while (idx < n && (unsigned long long)((long long)idx + 1LL) < kk) {
        int cnt = 0;
        unsigned long long p = (unsigned long long)((long long)idx + 1LL);
        while (p < kk) {
            if (p > (unsigned long long)(~0ULL >> 1)) {
                p = ~0ULL;
                cnt++;
                break;
            }
            p <<= 1;
            cnt++;
        }

        unsigned int exp = (cnt >= 127) ? 0u : (unsigned int)(127 - cnt);
        union {
            unsigned int u;
            float f;
        } u = { exp << 23 };
        float d = u.f;

        int idx_end_excl = idx + 1;
        if (cnt > 0) {
            unsigned int sh = (unsigned int)(cnt - 1);
            if (sh < 64U) {
                unsigned long long denom = 1ULL << sh;
                unsigned long long upper = (kk + denom - 1ULL) / denom; /* ceil(kk / 2^(cnt-1)) */
                if (upper > 1ULL) {
                    unsigned long long end_excl_ull = upper - 1ULL;     /* idx < upper-1 */
                    if (end_excl_ull > (unsigned long long)n) end_excl_ull = (unsigned long long)n;
                    idx_end_excl = (int)end_excl_ull;
                    if (idx_end_excl <= idx) idx_end_excl = idx + 1;
                }
            }
        }

        int i = idx;
        while (i < idx_end_excl) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(idx_end_excl - i));
            vfloat32m1_t vx = __riscv_vle32_v_f32m1(in + i, vl);
            vfloat32m1_t vy = __riscv_vfmul_vf_f32m1(vx, d, vl);
            __riscv_vse32_v_f32m1(out + i, vy, vl);
            i += (int)vl;
        }

        idx = idx_end_excl;
    }

    while (idx < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - idx));
        vfloat32m1_t vx = __riscv_vle32_v_f32m1(in + idx, vl);
        __riscv_vse32_v_f32m1(out + idx, vx, vl);
        idx += (int)vl;
    }
}
