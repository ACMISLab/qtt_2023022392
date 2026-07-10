/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5308
 * Dataset record id: teacher::codenet_d314d90ad50c0299_simple_seed::grounded_direct_v1
 * sample_id: codenet_d314d90ad50c0299_simple_seed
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
void furui(int K, int *restrict p) {
    for (int i = 0; i < K; i++) p[i] = 1;
    p[0] = p[1] = 0;
    for (int i = 2; i * i <= K; i++) {
        if (p[i]) {
            for (int j = i * i; j <= K; j += i) p[j] = 0;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void furui(int K, int *restrict p)
{
    for (int i = 0; i < K; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(K - i));
        vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
        __riscv_vse32_v_i32m1((int32_t *)p + i, vone, vl);
        i += (int)vl;
    }

    p[0] = 0;
    p[1] = 0;

    for (int i = 2; i * i <= K; i++) {
        if (p[i]) {
            const ptrdiff_t stride = (ptrdiff_t)i * (ptrdiff_t)sizeof(int32_t);
            for (int j = i * i; j <= K; ) {
                size_t max_elems = (size_t)((K - j) / i + 1);
                size_t vl = __riscv_vsetvl_e32m1(max_elems);
                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                __riscv_vsse32_v_i32m1((int32_t *)p + j, stride, vzero, vl);
                j += (int)vl * i;
            }
        }
    }
}
