/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3552
 * Dataset record id: teacher::codenet_88180506bb091c03_simple_seed::grounded_direct_v1
 * sample_id: codenet_88180506bb091c03_simple_seed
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
void calc(int *table, const int *m, int N) {
    for (int j = 0; j < 21; ++j) {
        table[j] = m[j] + N;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void calc(int *table, const int *m, int N)
{
    const int32_t *src = (const int32_t *)m;
    int32_t *dst = (int32_t *)table;
    int32_t add = (int32_t)N;

    for (int j = 0; j < 21; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(21 - j));
        vint32m1_t vm = __riscv_vle32_v_i32m1(src + j, vl);
        vint32m1_t vt = __riscv_vadd_vx_i32m1(vm, add, vl);
        __riscv_vse32_v_i32m1(dst + j, vt, vl);
        j += (int)vl;
    }
}
