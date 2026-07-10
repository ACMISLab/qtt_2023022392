/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4470
 * Dataset record id: teacher::codenet_ac59df671ee68422_simple_seed::grounded_direct_v1
 * sample_id: codenet_ac59df671ee68422_simple_seed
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
int c(const int *a, int w) {
    int n = a[0];
    int res = 0;
    for (int i = 0; n && i < w; i++) {
        if (n & 1) res++;
        n >>= 1;
    }
    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int c(const int *a, int w)
{
    int n = a[0];
    if (w <= 0 || n == 0) return 0;

    uint32_t x = (uint32_t)n;
    int extra = 0;

    if (w > 32) {
        if (n < 0) extra = w - 32;
        w = 32;
    }

    uint32_t mask = (w >= 32) ? 0xFFFFFFFFu : ((1u << (uint32_t)w) - 1u);
    x &= mask;

    int32_t parts[4];
    parts[0] = (int32_t)__builtin_popcount((unsigned)(x & 0xFFu));
    parts[1] = (int32_t)__builtin_popcount((unsigned)((x >> 8) & 0xFFu));
    parts[2] = (int32_t)__builtin_popcount((unsigned)((x >> 16) & 0xFFu));
    parts[3] = (int32_t)__builtin_popcount((unsigned)((x >> 24) & 0xFFu));
    parts[0] = (int32_t)(parts[0] + (int32_t)extra);

    size_t vl = __riscv_vsetvl_e32m1(4);
    vint32m1_t v = __riscv_vle32_v_i32m1(parts, vl);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(v, vacc, vl);

    int32_t sum = 0;
    (void)__riscv_vsetvl_e32m1(1);
    __riscv_vse32_v_i32m1(&sum, vred, 1);
    return (int)sum;
}
