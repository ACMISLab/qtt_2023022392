/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7150
 * Dataset record id: teacher::codenet_f2d966f6abcea793_simple_seed::grounded_direct_v1
 * sample_id: codenet_f2d966f6abcea793_simple_seed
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
void zero_tail_after_m(int *restrict x, int m, int l) {
    m++;
    for (int i = m; i <= l; ++i) {
        x[i] = 0;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void zero_tail_after_m(int *restrict x, int m, int l)
{
    int start = m + 1;
    if (start > l) {
        return;
    }

    int *p = x + start;
    size_t remaining = (size_t)(l - start + 1);
    while (remaining) {
        size_t vl = __riscv_vsetvl_e32m1(remaining);
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1((int32_t *)p, vz, vl);
        p += vl;
        remaining -= vl;
    }
}
