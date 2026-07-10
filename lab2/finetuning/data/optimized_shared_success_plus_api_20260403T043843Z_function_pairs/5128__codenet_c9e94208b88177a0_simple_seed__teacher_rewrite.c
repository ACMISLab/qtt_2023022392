/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5128
 * Dataset record id: teacher::codenet_c9e94208b88177a0_simple_seed::grounded_direct_v1
 * sample_id: codenet_c9e94208b88177a0_simple_seed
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
void init(int *room, int max, int *cnt) {
    int i;
    for (i = 0; i < max * max; ++i) {
        room[i] = 0;
    }
    *cnt = 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void init(int *room, int max, int *cnt)
{
    int n = max * max;
    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(n - i));
        vint32m8_t vzero = __riscv_vmv_v_x_i32m8(0, vl);
        __riscv_vse32_v_i32m8((int32_t *)(room + i), vzero, vl);
        i += (int)vl;
    }
    *cnt = 0;
}
