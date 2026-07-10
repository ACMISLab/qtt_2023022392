/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6750
 * Dataset record id: teacher::codenet_3b947e47d4100126_simple_seed::grounded_direct_v1
 * sample_id: codenet_3b947e47d4100126_simple_seed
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
int Sum(const int *restrict array, int p, int expect) {
    int sum = 0;
    for (int i = 0; i < p; ++i) {
        sum += (i != expect) ? array[i] : 0;
    }
    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int Sum(const int *restrict array, int p, int expect)
{
    if (p <= 0) {
        return 0;
    }

    const int32_t *base = (const int32_t *)array;

    const size_t vl = __riscv_vsetvl_e32m1((size_t)p);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl);

    int i = 0;
    for (; i + (int)vl <= p; i += (int)vl) {
        const vint32m1_t v = __riscv_vle32_v_i32m1(base + i, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
    }

    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
    const vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vl);
    int sum = __riscv_vmv_x_s_i32m1_i32(vred);

    for (; i < p; ++i) {
        sum += array[i];
    }
    if (expect >= 0 && expect < p) {
        sum -= array[expect];
    }
    return sum;
}
