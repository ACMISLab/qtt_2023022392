/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0704
 * Dataset record id: teacher::codenet_0a1fa2c824cc700f_simple_seed::grounded_direct_v1
 * sample_id: codenet_0a1fa2c824cc700f_simple_seed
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
int split_reverse_score(const int *arr, int n, int *out) {
    int sum = 0;
    for (int i = 0; i < n; ++i) {
        int v = arr[i] + arr[n - 1 - i];
        out[i] = v;
        sum += v;
    }
    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int split_reverse_score(const int *arr, int n, int *out)
{
    if (n <= 0) return 0;

    const size_t n_u = (size_t)n;
    const size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (size_t i = 0; i < n_u; ) {
        const size_t vl = __riscv_vsetvl_e32m1(n_u - i);

        const int32_t *a = (const int32_t *)(arr + i);
        const int32_t *b = (const int32_t *)(arr + (n_u - 1 - i));
        vint32m1_t va = __riscv_vle32_v_i32m1(a, vl);
        vint32m1_t vb = __riscv_vlse32_v_i32m1(b, -(ptrdiff_t)sizeof(int32_t), vl);
        vint32m1_t vc = __riscv_vadd_vv_i32m1(va, vb, vl);
        __riscv_vse32_v_i32m1((int32_t *)(out + i), vc, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, vc, vl);

        i += vl;
    }

    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    const vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    return (int)__riscv_vmv_x_s_i32m1_i32(red);
}
