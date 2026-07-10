/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4489
 * Dataset record id: teacher::codenet_ad1beb34db843136_simple_seed::grounded_direct_v1
 * sample_id: codenet_ad1beb34db843136_simple_seed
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
int is_prime_from_array(const int *values, int idx) {
    int candidate = values[idx];
    int is_prime = candidate >= 2;
    for (int i = 2; i < candidate; ++i) {
        is_prime = is_prime & (candidate % i != 0);
    }
    return is_prime;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int is_prime_from_array(const int *values, int idx)
{
    int candidate = values[idx];
    if (candidate < 2) {
        return 0;
    }
    if (candidate == 2 || candidate == 3) {
        return 1;
    }
    if ((candidate & 1) == 0) {
        return 0;
    }

    int limit = (int)sqrt((double)candidate);
    while ((long long)(limit + 1) * (long long)(limit + 1) <= (long long)candidate) {
        ++limit;
    }
    while ((long long)limit * (long long)limit > (long long)candidate) {
        --limit;
    }

    const uint32_t cand_u = (uint32_t)candidate;

    for (int d = 3; d <= limit; ) {
        int remaining = ((limit - d) >> 1) + 1;
        size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vstep = __riscv_vmul_vx_u32m1(vid, 2u, vl);
        vuint32m1_t vdiv = __riscv_vadd_vx_u32m1(vstep, (uint32_t)d, vl);

        vuint32m1_t vcand = __riscv_vmv_v_x_u32m1(cand_u, vl);
        vuint32m1_t vrem = __riscv_vremu_vv_u32m1(vcand, vdiv, vl);
        vbool32_t mzero = __riscv_vmseq_vx_u32m1_b32(vrem, 0u, vl);

        if (__riscv_vcpop_m_b32(mzero, vl) != 0) {
            return 0;
        }

        d += (int)(vl * 2);
    }

    return 1;
}
