/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6384
 * Dataset record id: teacher::codenet_a3f7d8ea364c9825_simple_seed::skeleton_first_v1
 * sample_id: codenet_a3f7d8ea364c9825_simple_seed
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
void eratos(int n, int *isPrime, const int *isComposite) {
    for (int i = 0; i < n; ++i) {
        isPrime[i] = (i >= 2) && (isComposite[i] == 0);
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void eratos(int n, int *isPrime, const int *isComposite)
{
    if (n <= 0) return;
    isPrime[0] = 0;
    if (n <= 1) return;
    isPrime[1] = 0;
    if (n <= 2) return;

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)(n - 2));
    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 2; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vc = __riscv_vle32_v_i32m1((const int32_t *)(isComposite + i), vl);
        vbool32_t mz = __riscv_vmseq_vx_i32m1_b32(vc, 0, vl);
        vint32m1_t vout = __riscv_vmerge_vxm_i32m1(vzero, 1, mz, vl);
        __riscv_vse32_v_i32m1((int32_t *)(isPrime + i), vout, vl);
        i += (int)vl;
    }
}
