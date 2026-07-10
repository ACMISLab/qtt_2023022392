/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6234
 * Dataset record id: teacher::codenet_bdaf0fbf063752d6_simple_seed::whitelist_strict_v1
 * sample_id: codenet_bdaf0fbf063752d6_simple_seed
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
int is_prime(const int *arr, int idx) {
    int n = *(arr + idx);
    if (n <= 1) {
        return 0;
    }
    for (int i = 2; i * i <= n; ++i) {
        if (n % i == 0) {
            return 0;
        }
    }
    return 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int is_prime(const int *arr, int idx)
{
    int n = *(arr + idx);
    if (n <= 1) return 0;
    if (n <= 3) return 1;
    if ((n & 1) == 0) return n == 2;

    uint32_t un = (uint32_t)n;
    uint32_t limit = (uint32_t)sqrt((double)un);

    for (uint32_t d0 = 3; d0 <= limit;) {
        size_t remaining = (size_t)((limit - d0) / 2u + 1u);
        size_t vl = __riscv_vsetvl_e32m1(remaining);

        vuint32m1_t idxv = __riscv_vid_v_u32m1(vl);
        vuint32m1_t twoidx = __riscv_vsll_vx_u32m1(idxv, 1, vl);
        vuint32m1_t dv = __riscv_vadd_vx_u32m1(twoidx, d0, vl);

        vuint32m1_t nv = __riscv_vmv_v_x_u32m1(un, vl);
        vuint32m1_t rem = __riscv_vremu_vv_u32m1(nv, dv, vl);
        vbool32_t m0 = __riscv_vmseq_vx_u32m1_b32(rem, 0u, vl);
        if (__riscv_vcpop_m_b32(m0, vl) != 0) return 0;

        d0 += (uint32_t)(2u * (uint32_t)vl);
    }

    return 1;
}
