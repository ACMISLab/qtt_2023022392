/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3952
 * Dataset record id: teacher::codenet_96ef3cf2c6cfe53e_simple_seed::grounded_direct_v1
 * sample_id: codenet_96ef3cf2c6cfe53e_simple_seed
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
int compute(int y, int m, int d, const int *arr, int *out, int n) {
    int base = (y % 3 == 0) ? 200 : 195;
    int offset = m + d;
    int sum = 1;
    for (int i = 0; i < n; ++i) {
        int v = arr[i] + offset;
        out[i] = v + base;
        sum += out[i];
    }
    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int compute(int y, int m, int d, const int *arr, int *out, int n)
{
    int base = (y % 3 == 0) ? 200 : 195;
    int offset = m + d;
    int add = offset + base;
    int sum = 1;

    if (n <= 0) {
        return sum;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    size_t i = 0;
    size_t n_full = ((size_t)n / vlmax) * vlmax;
    while (i < n_full) {
        vint32m1_t va = __riscv_vle32_v_i32m1((const int32_t *)(arr + i), vlmax);
        vint32m1_t vout = __riscv_vadd_vx_i32m1(va, (int32_t)add, vlmax);
        __riscv_vse32_v_i32m1((int32_t *)(out + i), vout, vlmax);
        vacc = __riscv_vadd_vv_i32m1(vacc, vout, vlmax);
        i += vlmax;
    }

    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, __riscv_vmv_v_x_i32m1(0, vlmax), vlmax);
    int32_t partial = 0;
    size_t vl1 = __riscv_vsetvl_e32m1(1);
    __riscv_vse32_v_i32m1(&partial, vred, vl1);
    sum += (int)partial;

    for (; (int)i < n; ++i) {
        int v = arr[i] + offset;
        out[i] = v + base;
        sum += out[i];
    }

    return sum;
}
