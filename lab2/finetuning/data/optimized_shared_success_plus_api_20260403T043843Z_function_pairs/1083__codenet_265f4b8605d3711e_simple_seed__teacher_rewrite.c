/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1083
 * Dataset record id: teacher::codenet_265f4b8605d3711e_simple_seed::grounded_direct_v1
 * sample_id: codenet_265f4b8605d3711e_simple_seed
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
void init(int *p, int n){
    for (int i = 0; i < n; ++i){
        p[i] = (i > 1);
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void init(int *p, int n)
{
    if (n <= 0) return;

    p[0] = 0;
    if (n > 1) {
        p[1] = 0;
    }

    int i = n > 2 ? 2 : n;
    for (; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t v1 = __riscv_vmv_v_x_i32m1(1, vl);
        __riscv_vse32_v_i32m1((int32_t *)p + i, v1, vl);
        i += (int)vl;
    }
}
