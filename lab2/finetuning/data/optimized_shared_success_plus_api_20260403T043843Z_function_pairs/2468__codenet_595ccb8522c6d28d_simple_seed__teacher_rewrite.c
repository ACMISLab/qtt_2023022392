/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2468
 * Dataset record id: teacher::codenet_595ccb8522c6d28d_simple_seed::grounded_direct_v1
 * sample_id: codenet_595ccb8522c6d28d_simple_seed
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
int is_prime_from_array(const int *a, int idx)
{
    int n = a[idx];
    if (n <= 1) return 0;
    for (int i = 2; i <= n / i; ++i) {
        if (n % i == 0) return 0;
    }
    return 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int is_prime_from_array(const int *a, int idx)
{
    int n = a[idx];
    if (n <= 1) {
        return 0;
    }

    int limit = (int)__builtin_sqrt((double)n);
    while ((int64_t)(limit + 1) * (int64_t)(limit + 1) <= (int64_t)n) {
        limit++;
    }
    while ((int64_t)limit * (int64_t)limit > (int64_t)n) {
        limit--;
    }

    if (limit < 2) {
        return 1;
    }

    size_t vl = __riscv_vsetvl_e32m1((size_t)(limit - 1));
    vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
    vbool32_t found = __riscv_vmclr_m_b32(vl);
    vuint32m1_t vn = __riscv_vmv_v_x_u32m1((uint32_t)n, vl);

    for (uint32_t base = 2; base <= (uint32_t)limit; base += (uint32_t)vl) {
        uint32_t remaining = (uint32_t)limit - base + 1;
        vbool32_t active = __riscv_vmsltu_vx_u32m1_b32(vid, remaining, vl);

        vuint32m1_t vdiv = __riscv_vadd_vx_u32m1(vid, base, vl);
        vuint32m1_t vrem = __riscv_vremu_vv_u32m1(vn, vdiv, vl);
        vbool32_t is_zero = __riscv_vmseq_vx_u32m1_b32(vrem, 0, vl);
        is_zero = __riscv_vmand_mm_b32(is_zero, active, vl);
        found = __riscv_vmor_mm_b32(found, is_zero, vl);
    }

    size_t hits = __riscv_vcpop_m_b32(found, vl);
    return hits ? 0 : 1;
}
