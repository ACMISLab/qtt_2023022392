/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2887
 * Dataset record id: teacher::codenet_6a510bc7e1ed7259_simple_seed::grounded_direct_v1
 * sample_id: codenet_6a510bc7e1ed7259_simple_seed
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
void calc(const int *x, int *table, int n, int N) {
    for (int i = 0; i < n; ++i) {
        table[i] = x[i] + N;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void calc(const int *x, int *table, int n, int N)
{
    int i = 0;
    for (; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(n - i));
        vint32m8_t vx = __riscv_vle32_v_i32m8((const int32_t *)(x + i), vl);
        vint32m8_t vy = __riscv_vadd_vx_i32m8(vx, (int32_t)N, vl);
        __riscv_vse32_v_i32m8((int32_t *)(table + i), vy, vl);
        i += (int)vl;
    }
}
