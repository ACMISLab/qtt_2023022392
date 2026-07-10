/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2574
 * Dataset record id: teacher::codenet_5cd24edf1a5d66b3_simple_seed::grounded_direct_v1
 * sample_id: codenet_5cd24edf1a5d66b3_simple_seed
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
void init_town_state(int town_num, int start, int inf, int *checked, int *dist) {
    for (int i = 0; i < town_num; i++) {
        checked[i] = 0;
        dist[i] = inf;
    }
    dist[start] = 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void init_town_state(int town_num, int start, int inf, int *checked, int *dist)
{
    for (int i = 0; i < town_num; ) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(town_num - i));
        vint32m8_t vzero = __riscv_vmv_v_x_i32m8(0, vl);
        vint32m8_t vinf = __riscv_vmv_v_x_i32m8((int32_t)inf, vl);
        __riscv_vse32_v_i32m8((int32_t *)(checked + i), vzero, vl);
        __riscv_vse32_v_i32m8((int32_t *)(dist + i), vinf, vl);
        i += (int)vl;
    }
    dist[start] = 0;
}
