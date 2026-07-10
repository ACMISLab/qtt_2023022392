/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4698
 * Dataset record id: teacher::codenet_b624fad42edb90c2_simple_seed::grounded_direct_v1
 * sample_id: codenet_b624fad42edb90c2_simple_seed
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
void era(int N, int *restrict Eratos) {
    for (int i = 0; i < N; ++i) {
        Eratos[i] = 1;
    }
    if (N > 0) Eratos[0] = 0;
    if (N > 1) Eratos[1] = 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void era(int N, int *restrict Eratos)
{
    if (N <= 0) {
        return;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vlmax);

    int i = 0;
    while (i < N) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(N - i));
        __riscv_vse32_v_i32m1(Eratos + i, vone, vl);
        i += (int)vl;
    }

    Eratos[0] = 0;
    if (N > 1) Eratos[1] = 0;
}
