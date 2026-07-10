/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7026
 * Dataset record id: teacher::codenet_af0a026f27a96b47_simple_seed::grounded_direct_v1
 * sample_id: codenet_af0a026f27a96b47_simple_seed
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
int sum_difference(const int *restrict a, unsigned n, const int *restrict b, unsigned m) {
    int difference = 0;
    for (unsigned i = 0; i < n; ++i) {
        difference += a[i];
    }
    for (unsigned i = 0; i < m; ++i) {
        difference -= b[i];
    }
    return difference;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int sum_difference(const int *restrict a, unsigned n, const int *restrict b, unsigned m)
{
    size_t vlmax = __riscv_vsetvl_e32m8((size_t)-1);
    vint32m8_t vacc = __riscv_vmv_v_x_i32m8(0, vlmax);

    unsigned i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(n - i));
        vint32m8_t va = __riscv_vle32_v_i32m8((const int32_t *)(a + i), vl);
        vacc = __riscv_vadd_vv_i32m8(vacc, va, vl);
        i += (unsigned)vl;
    }

    i = 0;
    while (i < m) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(m - i));
        vint32m8_t vb = __riscv_vle32_v_i32m8((const int32_t *)(b + i), vl);
        vacc = __riscv_vsub_vv_i32m8(vacc, vb, vl);
        i += (unsigned)vl;
    }

    size_t vl = __riscv_vsetvl_e32m8((size_t)-1);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, (size_t)1);
    vint32m1_t vred = __riscv_vredsum_vs_i32m8_i32m1(vacc, vzero, vl);
    int32_t out;
    __riscv_vse32_v_i32m1(&out, vred, (size_t)1);
    return (int)out;
}
