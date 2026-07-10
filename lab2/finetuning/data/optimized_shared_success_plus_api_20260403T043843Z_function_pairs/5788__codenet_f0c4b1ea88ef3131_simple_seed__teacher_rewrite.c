/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5788
 * Dataset record id: teacher::codenet_f0c4b1ea88ef3131_simple_seed::grounded_direct_v1
 * sample_id: codenet_f0c4b1ea88ef3131_simple_seed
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
void init(int *cards, int n) {
    for (int i = 0; i < n; ++i) {
        cards[i + 1] = n - i;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void init(int *cards, int n)
{
    if (n <= 0) return;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);

    int32_t offsets[vlmax];
    for (size_t j = 0; j < vlmax; ++j) offsets[j] = -(int32_t)j;

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t voff = __riscv_vle32_v_i32m1(offsets, vl);
        vint32m1_t vbase = __riscv_vmv_v_x_i32m1((int32_t)(n - i), vl);
        vint32m1_t vout = __riscv_vadd_vv_i32m1(vbase, voff, vl);
        __riscv_vse32_v_i32m1((int32_t *)(cards + i + 1), vout, vl);
        i += (int)vl;
    }
}
