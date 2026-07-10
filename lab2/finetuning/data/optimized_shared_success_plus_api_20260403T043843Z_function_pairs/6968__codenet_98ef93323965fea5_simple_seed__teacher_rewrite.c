/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6968
 * Dataset record id: teacher::codenet_98ef93323965fea5_simple_seed::grounded_direct_v1
 * sample_id: codenet_98ef93323965fea5_simple_seed
 * split: val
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
void solve(int *prime, int limit, int step) {
    prime[0] = 1;
    prime[1] = 1;
    for (int i = step + step; i <= limit; i += step) {
        int v = prime[i];
        prime[i] = v | 1;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void solve(int *prime, int limit, int step)
{
    prime[0] = 1;
    prime[1] = 1;

    if (step <= 0) {
        for (int i = step + step; i <= limit; i += step) {
            int v = prime[i];
            prime[i] = v | 1;
        }
        return;
    }

    int start = step + step;
    if (start > limit) {
        return;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)step * (ptrdiff_t)sizeof(int32_t);
    int32_t *p = (int32_t *)prime;

    int idx = start;
    while (idx <= limit) {
        size_t remaining = (size_t)((limit - idx) / step + 1);
        size_t vl = __riscv_vsetvl_e32m1(remaining);
        vint32m1_t vs = __riscv_vlse32_v_i32m1(p + idx, byte_stride, vl);
        vs = __riscv_vor_vx_i32m1(vs, 1, vl);
        __riscv_vsse32_v_i32m1(p + idx, byte_stride, vs, vl);
        idx += (int)vl * step;
    }
}
