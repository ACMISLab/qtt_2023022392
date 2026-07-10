/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6190
 * Dataset record id: teacher::codenet_a9354736b38ebc8a_simple_seed::whitelist_strict_v1
 * sample_id: codenet_a9354736b38ebc8a_simple_seed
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
int prime(const int *arr, int idx) {
    int a = arr[idx];
    if (a <= 1) return 0;
    for (long long i = 2; i * i <= a; ++i) {
        if (a % i == 0) return 0;
    }
    return 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int prime(const int *arr, int idx)
{
    int a = arr[idx];

    if (a <= 1) return 0;

    if ((a & 1) == 0) return a == 2;

    const uint32_t au = (uint32_t)a;
    long long limit = (long long)__builtin_sqrt((double)au);
    while ((limit + 1) * (limit + 1) <= (long long)au) limit++;
    while (limit * limit > (long long)au) limit--;

    long long i = 3;
    while (i <= limit) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(limit - i + 1));
        vuint32m1_t vidx = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vdiv = __riscv_vadd_vx_u32m1(vidx, (uint32_t)i, vl);
        vuint32m1_t va = __riscv_vmv_v_x_u32m1(au, vl);
        vuint32m1_t vrem = __riscv_vremu_vv_u32m1(va, vdiv, vl);
        vbool32_t m = __riscv_vmseq_vx_u32m1_b32(vrem, 0, vl);
        if (__riscv_vfirst_m_b32(m, vl) >= 0) return 0;
        i += (long long)vl;
    }

    return 1;
}
