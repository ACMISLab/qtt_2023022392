/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6757
 * Dataset record id: teacher::codenet_3e3a3927ea038a64_simple_seed::grounded_direct_v1
 * sample_id: codenet_3e3a3927ea038a64_simple_seed
 * split: val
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
void init(int cross[16 * 16]) {
    for (int i = 0; i < 16 * 16; i++) {
        cross[i] = -1;
    }
    cross[0] = 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void init(int cross[16 * 16])
{
    int *p = cross;
    const int n = 16 * 16;

    for (size_t i = 0; i < (size_t)n;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)n - i);
        vint32m1_t v = __riscv_vmv_v_x_i32m1(-1, vl);
        __riscv_vse32_v_i32m1(p + i, v, vl);
        i += vl;
    }

    cross[0] = 1;
}
