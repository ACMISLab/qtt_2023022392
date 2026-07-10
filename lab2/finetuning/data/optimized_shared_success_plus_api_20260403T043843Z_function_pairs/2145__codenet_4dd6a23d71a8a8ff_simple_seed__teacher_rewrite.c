/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2145
 * Dataset record id: teacher::codenet_4dd6a23d71a8a8ff_simple_seed::grounded_direct_v1
 * sample_id: codenet_4dd6a23d71a8a8ff_simple_seed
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
int isPrime(const int *x_ptr) {
    int x = x_ptr[0];
    if (x <= 1) return 0;
    for (int i = 2; i * i <= x; ++i) {
        if (x % i == 0) return 0;
    }
    return 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int isPrime(const int *x_ptr)
{
    int x = x_ptr[0];
    if (x <= 1) return 0;
    if (x <= 3) return 1;
    if ((x & 1) == 0) return 0;

    int limit = 1;
    while ((limit + 1) <= x / (limit + 1)) ++limit;
    if ((limit & 1) == 0) --limit;

    for (int i = 3; i <= limit; ) {
        int remaining = ((limit - i) >> 1) + 1;
        size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t voff = __riscv_vsll_vx_u32m1(vid, 1, vl);
        vuint32m1_t vdiv = __riscv_vadd_vx_u32m1(voff, (uint32_t)i, vl);
        vuint32m1_t vx = __riscv_vmv_v_x_u32m1((uint32_t)x, vl);
        vuint32m1_t vrem = __riscv_vremu_vv_u32m1(vx, vdiv, vl);
        vbool32_t m = __riscv_vmseq_vx_u32m1_b32(vrem, 0u, vl);
        if (__riscv_vfirst_m_b32(m, vl) >= 0) return 0;
        i += (int)(2 * vl);
    }

    return 1;
}
