/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2850
 * Dataset record id: teacher::codenet_68bc152f227a6d30_simple_seed::grounded_direct_v1
 * sample_id: codenet_68bc152f227a6d30_simple_seed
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
void simple_seed_rotate(int *ans, int *tmp, int b, int e) {
    for (int i = 0; i < b; ++i) {
        tmp[i] = ans[i];
    }
    for (int i = b; i < b + e; ++i) {
        ans[i - b] = ans[i];
    }
    for (int i = e; i < b + e; ++i) {
        ans[i] = tmp[i - e];
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_seed_rotate(int *ans, int *tmp, int b, int e)
{
    for (int i = 0; i < b; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(b - i));
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(ans + i), vl);
        __riscv_vse32_v_i32m1((int32_t *)(tmp + i), v, vl);
        i += (int)vl;
    }

    for (int i = 0; i < e; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(e - i));
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(ans + b + i), vl);
        __riscv_vse32_v_i32m1((int32_t *)(ans + i), v, vl);
        i += (int)vl;
    }

    for (int i = 0; i < b; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(b - i));
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(tmp + i), vl);
        __riscv_vse32_v_i32m1((int32_t *)(ans + e + i), v, vl);
        i += (int)vl;
    }
}
