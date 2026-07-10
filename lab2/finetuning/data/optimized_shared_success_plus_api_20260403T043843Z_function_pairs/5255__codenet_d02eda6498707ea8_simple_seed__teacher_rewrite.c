/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5255
 * Dataset record id: teacher::codenet_d02eda6498707ea8_simple_seed::grounded_direct_v1
 * sample_id: codenet_d02eda6498707ea8_simple_seed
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
void mark_composites(_Bool *restrict prime, int i, int max_n) {
    if (prime[i]) {
        for (int idx = i + i; idx <= max_n; idx += i) {
            prime[idx] = 0;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void mark_composites(_Bool *restrict prime, int i, int max_n)
{
    if (!prime[i]) {
        return;
    }

    int idx = i + i;
    if (idx > max_n) {
        return;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)i;
    while (idx <= max_n) {
        size_t avl = (size_t)((max_n - idx) / i + 1);
        size_t vl = __riscv_vsetvl_e8m1(avl);
        vuint8m1_t vz = __riscv_vmv_v_x_u8m1(0, vl);
        __riscv_vsse8_v_u8m1((uint8_t *)(prime + idx), byte_stride, vz, vl);
        idx += (int)(vl * (size_t)i);
    }
}
