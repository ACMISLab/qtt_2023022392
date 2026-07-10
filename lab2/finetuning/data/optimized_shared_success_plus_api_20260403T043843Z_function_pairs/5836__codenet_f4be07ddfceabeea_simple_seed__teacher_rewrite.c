/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5836
 * Dataset record id: teacher::codenet_f4be07ddfceabeea_simple_seed::grounded_direct_v1
 * sample_id: codenet_f4be07ddfceabeea_simple_seed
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
int mark_prime(int n, int *num) {
    if (n < 2) {
        num[n] = -1;
        return 0;
    }
    for (int i = 2; i * i <= n; ++i) {
        if (n % i == 0) {
            num[n] = -1;
            return 0;
        }
    }
    num[n] = 1;
    return 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int mark_prime(int n, int *num)
{
    if (n < 2) {
        num[n] = -1;
        return 0;
    }

    if ((n & 1) == 0) {
        num[n] = (n == 2) ? 1 : -1;
        return (n == 2);
    }

    int limit = 1;
    for (int d = 3; d <= n / d; d += 2) {
        limit = d;
    }

    for (int base = 3; base <= limit; ) {
        int remaining = ((limit - base) >> 1) + 1;
        size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vdiv =
            __riscv_vadd_vx_u32m1(__riscv_vmul_vx_u32m1(vid, 2u, vl), (uint32_t)base, vl);
        vuint32m1_t vn = __riscv_vmv_v_x_u32m1((uint32_t)n, vl);
        vuint32m1_t vrem = __riscv_vremu_vv_u32m1(vn, vdiv, vl);
        vbool32_t m0 = __riscv_vmseq_vx_u32m1_b32(vrem, 0u, vl);

        if (__riscv_vfirst_m_b32(m0, vl) >= 0) {
            num[n] = -1;
            return 0;
        }

        base += (int)(vl * 2u);
    }

    num[n] = 1;
    return 1;
}
