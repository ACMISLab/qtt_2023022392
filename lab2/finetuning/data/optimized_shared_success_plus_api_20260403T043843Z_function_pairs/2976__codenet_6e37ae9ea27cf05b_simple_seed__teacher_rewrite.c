/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2976
 * Dataset record id: teacher::codenet_6e37ae9ea27cf05b_simple_seed::grounded_direct_v1
 * sample_id: codenet_6e37ae9ea27cf05b_simple_seed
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
void prime(int *p, int max) {
    for (int i = 0; i <= 2 * max; ++i) {
        p[i] = 1;
    }
    for (int i = 2; i <= max; ++i) {
        int v = p[i];
        p[i] = (v != 0) * ((i == 2) || ((i & 1) != 0));
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void prime(int *p, int max)
{
    if (max < 0) return;

    int limit = 2 * max;
    int total = limit + 1;

    for (int i = 0; i < total; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(total - i));
        vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
        __riscv_vse32_v_i32m1((int32_t *)(p + i), vone, vl);
        i += (int)vl;
    }

    if (max >= 4) {
        int even_cnt = ((max - 4) >> 1) + 1;
        ptrdiff_t byte_stride = (ptrdiff_t)2 * (ptrdiff_t)sizeof(int);
        for (int j = 0; j < even_cnt; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(even_cnt - j));
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vsse32_v_i32m1((int32_t *)(p + 4 + (j * 2)), byte_stride, vzero, vl);
            j += (int)vl;
        }
    }
}
