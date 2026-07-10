/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0854
 * Dataset record id: teacher::codenet_14754773504e3273_simple_seed::grounded_direct_v1
 * sample_id: codenet_14754773504e3273_simple_seed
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
void simple_seed(int *restrict z) {
    for (int i = 0; i <= 100; ++i) {
        z[i] = i * i * i;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_seed(int *restrict z)
{
    for (int i = 0; i < 101; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(101 - i));

        vuint32m1_t v = __riscv_vid_v_u32m1(vl);
        v = __riscv_vadd_vx_u32m1(v, (uint32_t)i, vl);
        vuint32m1_t v2 = __riscv_vmul_vv_u32m1(v, v, vl);
        vuint32m1_t v3 = __riscv_vmul_vv_u32m1(v2, v, vl);
        __riscv_vse32_v_u32m1((uint32_t *)(z + i), v3, vl);
        i += (int)vl;
    }
}
