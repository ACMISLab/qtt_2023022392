/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6158
 * Dataset record id: teacher::codenet_93fb7fd95a6d47b9_simple_seed::whitelist_strict_v1
 * sample_id: codenet_93fb7fd95a6d47b9_simple_seed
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
int is_prime_from_array(const int *arr){
    int m = arr[0];
    int is_prime = (m >= 2) && ((m == 2) || (m % 2 != 0));
    for (int i = 3; i <= m / i; i += 2) {
        int divisible = (m % i == 0);
        is_prime = is_prime && (divisible == 0);
    }
    return is_prime;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int is_prime_from_array(const int *arr)
{
    const int m = arr[0];
    if (m < 2) {
        return 0;
    }
    if (m == 2) {
        return 1;
    }
    if ((m & 1) == 0) {
        return 0;
    }

    int limit = (int)__builtin_sqrt((double)m);
    while ((long long)(limit + 1) * (long long)(limit + 1) <= (long long)m) {
        ++limit;
    }
    while ((long long)limit * (long long)limit > (long long)m) {
        --limit;
    }
    if (limit < 3) {
        return 1;
    }

    const size_t vl = __riscv_vsetvl_e32m1((size_t)-1);
    const vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
    const vuint32m1_t vm = __riscv_vmv_v_x_u32m1((uint32_t)m, vl);

    vbool32_t any_div = __riscv_vmclr_m_b32(vl);
    for (int d = 3; d <= limit; d += (int)(2 * vl)) {
        vuint32m1_t divs =
            __riscv_vadd_vx_u32m1(__riscv_vmul_vx_u32m1(vid, 2u, vl), (uint32_t)d, vl);
        vbool32_t valid = __riscv_vmsleu_vx_u32m1_b32(divs, (uint32_t)limit, vl);

        vuint32m1_t rem = __riscv_vremu_vv_u32m1(vm, divs, vl);
        vbool32_t div0 = __riscv_vmseq_vx_u32m1_b32(rem, 0u, vl);

        any_div = __riscv_vmor_mm_b32(any_div, __riscv_vmand_mm_b32(valid, div0, vl), vl);
    }

    return __riscv_vcpop_m_b32(any_div, vl) == 0;
}
