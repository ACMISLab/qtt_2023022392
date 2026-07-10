/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6417
 * Dataset record id: teacher::codenet_df7815e29840d096_simple_seed::skeleton_first_v1
 * sample_id: codenet_df7815e29840d096_simple_seed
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
int is_prime_at(const int *arr, int idx) {
    int x = arr[idx];
    int i;
    if (x < 2) return 0;
    else if (x == 2) return 1;
    if (x % 2 == 0) return 0;
    for (i = 3; i * i <= x; i += 2) {
        if (x % i == 0) return 0;
    }
    return 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int is_prime_at(const int *arr, int idx)
{
    int x = arr[idx];
    if (x < 2) return 0;
    if (x == 2) return 1;
    if ((x & 1) == 0) return 0;

    const uint32_t ux = (uint32_t)x;
    int limit = (int)__builtin_sqrt((double)ux);
    if (limit < 3) return 1;

    int i = 3;
    while (i <= limit) {
        int remaining = ((limit - i) >> 1) + 1;
        size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vcand = __riscv_vadd_vx_u32m1(__riscv_vmul_vx_u32m1(vid, 2u, vl), (uint32_t)i, vl);

        vuint32m1_t vxv = __riscv_vmv_v_x_u32m1(ux, vl);
        vuint32m1_t vrem = __riscv_vremu_vv_u32m1(vxv, vcand, vl);
        vbool32_t mdiv = __riscv_vmseq_vx_u32m1_b32(vrem, 0u, vl);
        if (__riscv_vcpop_m_b32(mdiv, vl) != 0) return 0;

        i += (int)(2 * (int)vl);
    }

    return 1;
}
