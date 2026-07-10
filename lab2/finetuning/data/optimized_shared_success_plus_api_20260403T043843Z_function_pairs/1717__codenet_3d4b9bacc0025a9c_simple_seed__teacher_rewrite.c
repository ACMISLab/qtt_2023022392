/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1717
 * Dataset record id: teacher::codenet_3d4b9bacc0025a9c_simple_seed::grounded_direct_v1
 * sample_id: codenet_3d4b9bacc0025a9c_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
void seed_restore_cell(int *r, int *che, int *d, int total, int idx)
{
    int i = 0;
    int value = d[idx];
    r[*che] = value;
    *che = *che + 1;
    while (i < total) {
        d[i] = -1;
        i++;
    }
    d[idx] = r[*che - 1];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void seed_restore_cell(int *r, int *che, int *d, int total, int idx)
{
    int che0 = *che;
    int value = d[idx];
    r[che0] = value;
    *che = che0 + 1;

    for (int i = 0; i < total; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(total - i));
        vint32m1_t vneg1 = __riscv_vmv_v_x_i32m1((int32_t)-1, vl);
        __riscv_vse32_v_i32m1((int32_t *)(d + i), vneg1, vl);
        i += (int)vl;
    }

    d[idx] = value;
}
