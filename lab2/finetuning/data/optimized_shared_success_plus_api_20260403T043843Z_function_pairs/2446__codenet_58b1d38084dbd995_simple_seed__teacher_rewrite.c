/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2446
 * Dataset record id: teacher::codenet_58b1d38084dbd995_simple_seed::grounded_direct_v1
 * sample_id: codenet_58b1d38084dbd995_simple_seed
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
void initialization(int *memo, int *ans) {
    for (int j = 0; j < 21; j++) {
        memo[j] = 0;
        ans[j] = 0;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void initialization(int *memo, int *ans)
{
    size_t off = 0;
    size_t n = 21;
    while (n) {
        size_t vl = __riscv_vsetvl_e32m8(n);
        const vint32m8_t vz = __riscv_vmv_v_x_i32m8(0, vl);
        __riscv_vse32_v_i32m8((int32_t *)(memo + off), vz, vl);
        __riscv_vse32_v_i32m8((int32_t *)(ans + off), vz, vl);
        off += vl;
        n -= vl;
    }
}
