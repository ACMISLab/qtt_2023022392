/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3526
 * Dataset record id: teacher::codenet_86ffa533bc78d83c_simple_seed::grounded_direct_v1
 * sample_id: codenet_86ffa533bc78d83c_simple_seed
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
void init(int *restrict map, int *restrict N, int *restrict M, int *restrict get) {
    for (int i = 0; i < 900; ++i) {
        map[i] = 0;
    }
    *N = 0;
    *M = 0;
    *get = 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void init(int *restrict map, int *restrict N, int *restrict M, int *restrict get)
{
    int i = 0;
    while (i < 900) {
        size_t vl = __riscv_vsetvl_e32m4((size_t)(900 - i));
        vint32m4_t vz = __riscv_vmv_v_x_i32m4(0, vl);
        __riscv_vse32_v_i32m4((int32_t *)(map + i), vz, vl);
        i += (int)vl;
    }

    *N = 0;
    *M = 0;
    *get = 0;
}
