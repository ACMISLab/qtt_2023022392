/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6666
 * Dataset record id: teacher::codenet_10c2a89ada89fe1b_simple_seed::grounded_direct_v1
 * sample_id: codenet_10c2a89ada89fe1b_simple_seed
 * split: val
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
void init_num(int *num, int s) {
    int i;
    for (i = 0; i < s * s; i++) {
        num[i] = -1;
    }
    num[0] = 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void init_num(int *num, int s)
{
    int n = s * s;

    if (n > 0) {
        int32_t *dst = (int32_t *)num;
        int remaining = n;
        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
            vint32m1_t v = __riscv_vmv_v_x_i32m1(-1, vl);
            __riscv_vse32_v_i32m1(dst, v, vl);
            dst += (ptrdiff_t)vl;
            remaining -= (int)vl;
        }
    }

    num[0] = 1;
}
