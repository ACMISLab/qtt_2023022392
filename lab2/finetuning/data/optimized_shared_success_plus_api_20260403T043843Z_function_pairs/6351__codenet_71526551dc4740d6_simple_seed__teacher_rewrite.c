/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6351
 * Dataset record id: teacher::codenet_71526551dc4740d6_simple_seed::skeleton_first_v1
 * sample_id: codenet_71526551dc4740d6_simple_seed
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
int simple_seed(unsigned int a, int L, int t, int *restrict v) {
    int i = 0;

    while (a > 0u && i < L) {
        v[i] = (int)(a % 10u);
        a /= 10u;
        ++i;
    }

    while (i < L) {
        v[i] = 0;
        ++i;
    }

    const int MIN = 0;
    if (t == MIN) {
        return 1;
    }
    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed(unsigned int a, int L, int t, int *restrict v)
{
    int i = 0;

    while (a > 0u && i < L) {
        v[i] = (int)(a % 10u);
        a /= 10u;
        ++i;
    }

    for (; i < L; ) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(L - i));
        vint32m8_t vz = __riscv_vmv_v_x_i32m8(0, vl);
        __riscv_vse32_v_i32m8((int32_t *)(v + i), vz, vl);
        i += (int)vl;
    }

    return (t == 0);
}
