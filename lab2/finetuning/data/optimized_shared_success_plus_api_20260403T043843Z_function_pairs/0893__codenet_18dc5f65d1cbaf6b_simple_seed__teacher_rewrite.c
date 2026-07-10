/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0893
 * Dataset record id: teacher::codenet_18dc5f65d1cbaf6b_simple_seed::grounded_direct_v1
 * sample_id: codenet_18dc5f65d1cbaf6b_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
void normalize_mod_values(const long long *src, long long *dst, int n, long long mod) {
    int i = 0;
    while (i < n) {
        long long u = src[i] % mod;
        if (u < 0) u += mod;
        dst[i] = u;
        ++i;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void normalize_mod_values(const long long *src, long long *dst, int n, long long mod)
{
    if (n <= 0) {
        return;
    }

    const int64_t *s = (const int64_t *)src;
    int64_t *d = (int64_t *)dst;
    const int64_t m = (int64_t)mod;

    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));
        vint64m1_t v = __riscv_vle64_v_i64m1(s + i, vl);

        vint64m1_t r = __riscv_vrem_vx_i64m1(v, m, vl);
        vbool64_t neg = __riscv_vmslt_vx_i64m1_b64(r, 0, vl);
        r = __riscv_vadd_vx_i64m1_m(neg, r, m, vl);

        __riscv_vse64_v_i64m1(d + i, r, vl);
        i += (int)vl;
    }
}
