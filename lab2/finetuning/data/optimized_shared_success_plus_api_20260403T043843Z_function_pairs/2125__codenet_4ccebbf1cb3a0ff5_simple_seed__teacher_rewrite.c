/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2125
 * Dataset record id: teacher::codenet_4ccebbf1cb3a0ff5_simple_seed::grounded_direct_v1
 * sample_id: codenet_4ccebbf1cb3a0ff5_simple_seed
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
void init(int max, int w, int *restrict pazzle) {
    int total = max * w;
    for (int i = 0; i < total; ++i) {
        pazzle[i] = 0;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void init(int max, int w, int *restrict pazzle)
{
    int total = max * w;
    for (int i = 0; i < total; ) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(total - i));
        vint32m8_t vz = __riscv_vmv_v_x_i32m8(0, vl);
        __riscv_vse32_v_i32m8(pazzle + i, vz, vl);
        i += (int)vl;
    }
}
