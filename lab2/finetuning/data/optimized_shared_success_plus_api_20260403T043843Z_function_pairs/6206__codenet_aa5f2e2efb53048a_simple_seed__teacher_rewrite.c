/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6206
 * Dataset record id: teacher::codenet_aa5f2e2efb53048a_simple_seed::whitelist_strict_v1
 * sample_id: codenet_aa5f2e2efb53048a_simple_seed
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
void update(const int *src, int *dst, int n, int x) {
    int offset = (x > 0) ? x : n + 1;
    for (int i = 0; i < n; ++i) {
        int base = src[i];
        int cand = (i >= offset) ? (src[i - offset] + 1) : base;
        dst[i] = (cand < base) ? cand : base;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void update(const int *src, int *dst, int n, int x)
{
    if (n <= 0) return;

    int offset = (x > 0) ? x : (n + 1);

    const int32_t *src32 = (const int32_t *)src;
    int32_t *dst32 = (int32_t *)dst;

    uintptr_t s = (uintptr_t)src32;
    uintptr_t d = (uintptr_t)dst32;
    uintptr_t bytes = (uintptr_t)n * (uintptr_t)sizeof(int32_t);
    if ((d < s + bytes) && (s < d + bytes)) {
        for (int i = 0; i < n; ++i) {
            int base = src[i];
            int cand = (i >= offset) ? (src[i - offset] + 1) : base;
            dst[i] = (cand < base) ? cand : base;
        }
        return;
    }

    if (offset > n) {
        size_t i = 0;
        const size_t n_u = (size_t)n;
        while (i < n_u) {
            size_t vl = __riscv_vsetvl_e32m8(n_u - i);
            vint32m8_t v = __riscv_vle32_v_i32m8(src32 + i, vl);
            __riscv_vse32_v_i32m8(dst32 + i, v, vl);
            i += vl;
        }
        return;
    }

    const size_t n_u = (size_t)n;
    const size_t off = (size_t)offset;

    size_t i = 0;
    while (i < off) {
        size_t vl = __riscv_vsetvl_e32m8(off - i);
        vint32m8_t v = __riscv_vle32_v_i32m8(src32 + i, vl);
        __riscv_vse32_v_i32m8(dst32 + i, v, vl);
        i += vl;
    }

    while (i < n_u) {
        size_t vl = __riscv_vsetvl_e32m4(n_u - i);
        vint32m4_t vbase = __riscv_vle32_v_i32m4(src32 + i, vl);
        vint32m4_t vprev = __riscv_vle32_v_i32m4(src32 + (i - off), vl);
        vint32m4_t vcand = __riscv_vadd_vx_i32m4(vprev, 1, vl);
        vint32m4_t vout = __riscv_vmin_vv_i32m4(vcand, vbase, vl);
        __riscv_vse32_v_i32m4(dst32 + i, vout, vl);
        i += vl;
    }
}
