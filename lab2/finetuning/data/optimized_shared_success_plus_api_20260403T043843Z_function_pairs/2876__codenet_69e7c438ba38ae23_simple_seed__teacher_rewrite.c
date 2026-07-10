/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2876
 * Dataset record id: teacher::codenet_69e7c438ba38ae23_simple_seed::grounded_direct_v1
 * sample_id: codenet_69e7c438ba38ae23_simple_seed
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
void add_V(int v, int *V, int *Pro, int inf) {
    *V = v;
    for (int i = 0; i < v * v; ++i) {
        Pro[i] = inf;
    }
    for (int i = 0; i < v; ++i) {
        Pro[i * v + i] = 0;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void add_V(int v, int *V, int *Pro, int inf)
{
    *V = v;

    int n = v * v;
    for (int i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vinf = __riscv_vmv_v_x_i32m1((int32_t)inf, vl);
        __riscv_vse32_v_i32m1((int32_t *)(Pro + i), vinf, vl);
        i += (int)vl;
    }

    for (int i = 0; i < v; ++i) {
        Pro[i * v + i] = 0;
    }
}
