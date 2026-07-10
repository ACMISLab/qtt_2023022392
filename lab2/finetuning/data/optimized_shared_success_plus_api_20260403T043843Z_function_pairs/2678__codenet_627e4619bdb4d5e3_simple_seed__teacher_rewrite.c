/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2678
 * Dataset record id: teacher::codenet_627e4619bdb4d5e3_simple_seed::grounded_direct_v1
 * sample_id: codenet_627e4619bdb4d5e3_simple_seed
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
void init(int *a, int *b, int *c) {
    for (int i = 0; i < 4; ++i) {
        a[i] = 0;
        b[i] = 0;
        c[i] = 0;
    }
    c[4] = 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void init(int *a, int *b, int *c)
{
    size_t vl = __riscv_vsetvl_e32m1(4);
    vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
    __riscv_vse32_v_i32m1((int32_t *)a, vz, vl);
    __riscv_vse32_v_i32m1((int32_t *)b, vz, vl);
    __riscv_vse32_v_i32m1((int32_t *)c, vz, vl);
    c[4] = 0;
}
