/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7172
 * Dataset record id: teacher::codenet_2298d55cf05091a5_simple_seed::whitelist_strict_v1
 * sample_id: codenet_2298d55cf05091a5_simple_seed
 * split: val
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
int is_prime_from_ptr(const int *x_ptr) {
    int x = x_ptr[0];
    if (x < 2) return 0;
    if (x == 2) return 1;
    if (x % 2 == 0) return 0;
    for (int i = 3; i * i <= x; ++i) {
        if (x % i == 0) return 0;
    }
    return 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int is_prime_from_ptr(const int *x_ptr)
{
    int x = x_ptr[0];
    if (x < 2) return 0;
    if (x == 2) return 1;
    if ((x & 1) == 0) return 0;

    int limit = (int)__builtin_sqrt((double)x);
    while ((int64_t)(limit + 1) * (int64_t)(limit + 1) <= (int64_t)x) ++limit;
    while ((int64_t)limit * (int64_t)limit > (int64_t)x) --limit;

    for (int i = 3; i <= limit;) {
        size_t remaining = (size_t)((limit - i) / 2 + 1);
        size_t vl = __riscv_vsetvl_e32m1(remaining);

        vuint32m1_t idx = __riscv_vid_v_u32m1(vl);
        vuint32m1_t d = __riscv_vadd_vx_u32m1(__riscv_vsll_vx_u32m1(idx, 1, vl), (uint32_t)i, vl);

        vuint32m1_t vx = __riscv_vmv_v_x_u32m1((uint32_t)x, vl);
        vuint32m1_t rem = __riscv_vremu_vv_u32m1(vx, d, vl);
        vbool32_t m = __riscv_vmseq_vx_u32m1_b32(rem, 0, vl);
        if (__riscv_vcpop_m_b32(m, vl) != 0) return 0;

        i += (int)(vl * 2);
    }
    return 1;
}
