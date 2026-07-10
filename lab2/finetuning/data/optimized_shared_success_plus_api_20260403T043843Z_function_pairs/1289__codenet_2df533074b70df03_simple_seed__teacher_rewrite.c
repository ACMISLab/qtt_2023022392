/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1289
 * Dataset record id: teacher::codenet_2df533074b70df03_simple_seed::grounded_direct_v1
 * sample_id: codenet_2df533074b70df03_simple_seed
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
void initMap(int map[restrict static 441]) {
    for (int i = 0; i < 441; ++i) {
        map[i] = 0;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void initMap(int map[restrict static 441])
{
    size_t i = 0;
    while (i < (size_t)441) {
        size_t vl = __riscv_vsetvl_e32m4((size_t)441 - i);
        vint32m4_t vz = __riscv_vmv_v_x_i32m4(0, vl);
        __riscv_vse32_v_i32m4((int32_t *)(map + i), vz, vl);
        i += vl;
    }
}
