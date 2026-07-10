/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0887
 * Dataset record id: teacher::codenet_181c7a93cd10e03a_simple_seed::grounded_direct_v1
 * sample_id: codenet_181c7a93cd10e03a_simple_seed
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
int simple_seed(const int *restrict ret, int l) {
    int res = 0;
    int base = 1;

    for (int i = 0; i < l; ++i) {
        base *= 10;
    }

    for (int i = l - 1; i >= 0; --i) {
        res += ret[i];
    }
    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed(const int *restrict ret, int l)
{
    int base = 1;

    for (int j = 0; j < l; ++j) {
        base *= 10;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)l);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 0; i < l; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(l - i));
        const int32_t *p = (const int32_t *)(ret + i);
        vint32m1_t v = __riscv_vle32_v_i32m1(p, vl);
        vacc = __riscv_vadd_vv_i32m1_tu(vacc, vacc, v, vl);
        i += (int)vl;
    }

    (void)__riscv_vsetvl_e32m1(vlmax);
    vint32m1_t acc0 = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t sumv = __riscv_vredsum_vs_i32m1_i32m1(vacc, acc0, vlmax);

    int32_t tmp;
    size_t vl1 = __riscv_vsetvl_e32m1((size_t)1);
    __riscv_vse32_v_i32m1(&tmp, sumv, vl1);
    int res = (int)tmp;

    (void)base;
    return res;
}
