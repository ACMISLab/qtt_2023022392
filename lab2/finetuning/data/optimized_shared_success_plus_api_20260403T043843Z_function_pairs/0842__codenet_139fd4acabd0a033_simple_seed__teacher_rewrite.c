/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0842
 * Dataset record id: teacher::codenet_139fd4acabd0a033_simple_seed::grounded_direct_v1
 * sample_id: codenet_139fd4acabd0a033_simple_seed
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
void mark_composites(int n, int *restrict prime) {
    for (int i = 1; (long long)(i + 1) * (i + 1) <= n; ++i) {
        int base = i + 1;
        int active = prime[i];
        for (int j = base; (long long)base * j <= n; ++j) {
            int idx = base * j - 1;
            prime[idx] = active ? 0 : prime[idx];
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void mark_composites(int n, int *restrict prime)
{
    for (int i = 1; (long long)(i + 1) * (i + 1) <= n; ++i) {
        int base = i + 1;
        int active = prime[i];
        if (!active) {
            continue;
        }

        int j_end = n / base;
        int count = j_end - base + 1;
        int idx0 = base * base - 1;

        int t = 0;
        ptrdiff_t stride = (ptrdiff_t)base * (ptrdiff_t)sizeof(int32_t);
        int32_t *p0 = (int32_t *)prime + idx0;

        while (t < count) {
            size_t vl = __riscv_vsetvl_e32m8((size_t)(count - t));
            vint32m8_t vzero = __riscv_vmv_v_x_i32m8(0, vl);
            __riscv_vsse32_v_i32m8(p0 + (size_t)t * (size_t)base, stride, vzero, vl);
            t += (int)vl;
        }
    }
}
