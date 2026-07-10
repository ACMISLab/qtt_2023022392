/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0972
 * Dataset record id: teacher::codenet_205bf83f0a97db12_simple_seed::grounded_direct_v1
 * sample_id: codenet_205bf83f0a97db12_simple_seed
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
int simple_seed(const int *restrict ret, int *restrict retf, int len, int calc) {
    while (calc > 0) {
        calc /= 10;
    }

    int retfi = 0;
    for (int i = 0; i < len; ++i) {
        retf[i] = ret[len - i - 1];
        retfi += retf[i];
    }
    return retfi;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed(const int *restrict ret, int *restrict retf, int len, int calc)
{
    while (calc > 0) {
        calc /= 10;
    }

    if (len <= 0) return 0;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)len);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 0; i < len; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(len - i));

        const int32_t *base = (const int32_t *)(ret + (len - i - 1));
        vint32m1_t v = __riscv_vlse32_v_i32m1(base, (ptrdiff_t)-4, vl);

        __riscv_vse32_v_i32m1((int32_t *)(retf + i), v, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);

        i += (int)vl;
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    int32_t sum = 0;
    size_t vl1 = __riscv_vsetvl_e32m1(1);
    __riscv_vse32_v_i32m1(&sum, vsum, vl1);
    return (int)sum;
}
