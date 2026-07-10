/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2898
 * Dataset record id: teacher::codenet_6ab063aa9c27ac81_simple_seed::grounded_direct_v1
 * sample_id: codenet_6ab063aa9c27ac81_simple_seed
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
int sum_split(const int *restrict s, int n, int i) {
    int temp = 0;
    for (int j = 0; j < i; ++j) {
        temp += s[j];
    }
    for (int j = i; j < n; ++j) {
        temp += s[j];
    }
    return temp;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int sum_split(const int *restrict s, int n, int i)
{
    (void)i;
    if (n <= 0) {
        return 0;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int j = 0; j < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - j));
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(s + j), vl);
        vsum = __riscv_vadd_vv_i32m1(vsum, v, vl);
        j += (int)vl;
    }

    vint32m1_t acc0 = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vsum, acc0, vlmax);

    int32_t lane0;
    size_t vl1 = __riscv_vsetvl_e32m1((size_t)1);
    __riscv_vse32_v_i32m1(&lane0, red, vl1);
    return (int)lane0;
}
