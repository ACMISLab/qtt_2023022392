/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6274
 * Dataset record id: teacher::codenet_e182135a23679382_simple_seed::whitelist_strict_v1
 * sample_id: codenet_e182135a23679382_simple_seed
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
void clear_multiples(int n, int *restrict v) {
    for (int i = 2; i < n; ++i) {
        for (int j = 2 * i; j < 2 * n; j += i) {
            v[j] = 0;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void clear_multiples(int n, int *restrict v) {
    if (n <= 2) {
        return;
    }

    int32_t *restrict v32 = (int32_t *restrict)v;
    const int limit = n + n;

    for (int step = 2; step < n; ++step) {
        int j = step + step;
        while (j < limit) {
            unsigned remaining = (unsigned)((limit - 1 - j) / step + 1);
            size_t vl = __riscv_vsetvl_e32m1(remaining);

            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            vuint32m1_t idx = __riscv_vmul_vx_u32m1(vid, (uint32_t)step, vl);
            idx = __riscv_vadd_vx_u32m1(idx, (uint32_t)j, vl);
            idx = __riscv_vsll_vx_u32m1(idx, 2, vl);

            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vsuxei32_v_i32m1(v32, idx, vz, vl);

            j += (int)vl * step;
        }
    }
}
