/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1812
 * Dataset record id: teacher::codenet_412d04a63ad921a2_simple_seed::grounded_direct_v1
 * sample_id: codenet_412d04a63ad921a2_simple_seed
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
void bomber(int h, const int *restrict bomb, int *restrict fie, void (*fall_fn)(int)) {
    const int total = 5 * h;
    for (int k = 0; k < total; ++k) {
        fie[k] = (bomb[k] == 1) ? 0 : fie[k];
    }
    for (int j = 0; j < 5; ++j) {
        fall_fn(j);
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void bomber(int h, const int *restrict bomb, int *restrict fie, void (*fall_fn)(int))
{
    const int total = 5 * h;
    int k = 0;
    while (k < total) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(total - k));
        vint32m8_t vbomb = __riscv_vle32_v_i32m8((const int32_t *)(bomb + k), vl);
        vbool4_t m_one = __riscv_vmseq_vx_i32m8_b4(vbomb, 1, vl);

        vint32m8_t vfie = __riscv_vle32_v_i32m8((const int32_t *)(fie + k), vl);
        vint32m8_t vout = __riscv_vmerge_vxm_i32m8(vfie, 0, m_one, vl);
        __riscv_vse32_v_i32m8((int32_t *)(fie + k), vout, vl);

        k += (int)vl;
    }

    for (int j = 0; j < 5; ++j) {
        fall_fn(j);
    }
}
