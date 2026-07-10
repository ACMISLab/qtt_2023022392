/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2408
 * Dataset record id: teacher::codenet_57620274224fbe67_simple_seed::grounded_direct_v1
 * sample_id: codenet_57620274224fbe67_simple_seed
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
int make(int max_value, int *restrict p, int capacity) {
    int n = 0;
    int count = 0;
    int now = 0;
    while (count < capacity && now < max_value) {
        p[count] = now;
        ++count;
        ++n;
        now = (n * (n + 1) * (n + 2)) / 6;
    }
    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int make(int max_value, int *restrict p, int capacity)
{
    if (capacity <= 0 || max_value <= 0) return 0;

    int count = 0;

    while (count < capacity) {
        int remaining = capacity - count;
        size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
        if (vl == 0) break;

        int n0 = count;
        int64_t f0_64 = (int64_t)n0 * (n0 + 1) * (n0 + 2) / 6;
        int32_t f0 = (int32_t)f0_64;
        if (f0 >= max_value) break;

        int nlast = n0 + (int)vl - 1;
        int64_t flast_64 = (int64_t)nlast * (nlast + 1) * (nlast + 2) / 6;
        int32_t flast = (int32_t)flast_64;
        if (flast >= max_value) break;

        int64_t d1_64 = (int64_t)(n0 + 1) * (n0 + 2) / 2;
        int32_t d1 = (int32_t)d1_64;
        int32_t d2 = (int32_t)(n0 + 2);

        vuint32m1_t vi = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vim1 = __riscv_vsub_vx_u32m1(vi, 1, vl);
        vuint32m1_t vim2 = __riscv_vsub_vx_u32m1(vi, 2, vl);

        vuint32m1_t vc2 = __riscv_vmul_vv_u32m1(vi, vim1, vl);
        vc2 = __riscv_vsrl_vx_u32m1(vc2, 1, vl);

        vuint32m1_t vc3 = __riscv_vmul_vv_u32m1(vc2, vim2, vl);
        vc3 = __riscv_vdivu_vx_u32m1(vc3, 3, vl);

        vuint32m1_t vbase = __riscv_vmv_v_x_u32m1((uint32_t)f0, vl);
        vuint32m1_t v1 = __riscv_vmul_vx_u32m1(vi, (uint32_t)d1, vl);
        vuint32m1_t v2 = __riscv_vmul_vx_u32m1(vc2, (uint32_t)d2, vl);

        vuint32m1_t v = __riscv_vadd_vv_u32m1(vbase, v1, vl);
        v = __riscv_vadd_vv_u32m1(v, v2, vl);
        v = __riscv_vadd_vv_u32m1(v, vc3, vl);

        __riscv_vse32_v_u32m1((uint32_t *)(p + count), v, vl);
        count += (int)vl;
    }

    while (count < capacity) {
        int n = count;
        int now = (int)((int64_t)n * (n + 1) * (n + 2) / 6);
        if (now >= max_value) break;
        p[count++] = now;
    }

    return count;
}
