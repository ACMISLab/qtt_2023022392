/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5899
 * Dataset record id: teacher::codenet_fa08893510121346_simple_seed::grounded_direct_v1
 * sample_id: codenet_fa08893510121346_simple_seed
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
void init_desc(int *d, int n, int inf_value){
    for (int i = n - 1; i >= 0; --i) {
        d[i] = inf_value;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void init_desc(int *d, int n, int inf_value)
{
    if (n <= 0) return;

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(n - i));
        vint32m8_t v = __riscv_vmv_v_x_i32m8((int32_t)inf_value, vl);
        __riscv_vse32_v_i32m8((int32_t *)(d + i), v, vl);
        i += (int)vl;
    }
}
