/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5431
 * Dataset record id: teacher::codenet_d804e547e45a3f98_simple_seed::grounded_direct_v1
 * sample_id: codenet_d804e547e45a3f98_simple_seed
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
void bomber(int h, const int *restrict bomb, int *restrict fie, void (*fall)(int)) {
    for (int j = 0; j < 5; ++j) {
        const int base = j * h;
        for (int i = 0; i < h; ++i) {
            const int idx = base + i;
            fie[idx] = (bomb[idx] == 1) ? 0 : fie[idx];
        }
    }
    for (int i = 0; i < 5; ++i) {
        fall(i);
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void bomber(int h, const int *restrict bomb, int *restrict fie,
            void (*fall)(int))
{
    if (h > 0) {
        const int total = h * 5;

        int idx = 0;
        while (idx < total) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(total - idx));

            vint32m1_t vb =
                __riscv_vle32_v_i32m1((const int32_t *)(bomb + idx), vl);
            vint32m1_t vf =
                __riscv_vle32_v_i32m1((const int32_t *)(fie + idx), vl);

            vbool32_t m = __riscv_vmseq_vx_i32m1_b32(vb, (int32_t)1, vl);
            vf = __riscv_vmerge_vxm_i32m1(vf, (int32_t)0, m, vl);

            __riscv_vse32_v_i32m1((int32_t *)(fie + idx), vf, vl);

            idx += (int)vl;
        }
    }

    for (int i = 0; i < 5; ++i) {
        fall(i);
    }
}
