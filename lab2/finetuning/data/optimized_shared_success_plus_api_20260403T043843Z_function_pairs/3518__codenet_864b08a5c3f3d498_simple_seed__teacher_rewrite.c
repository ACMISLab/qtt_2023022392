/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3518
 * Dataset record id: teacher::codenet_864b08a5c3f3d498_simple_seed::grounded_direct_v1
 * sample_id: codenet_864b08a5c3f3d498_simple_seed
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
void normalize_eratos_flags(int *Eratos, int N) {
    for (int i = 0; i < N; ++i) {
        int keep = (i >= 2) && (Eratos[i] != 0);
        Eratos[i] = keep;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void normalize_eratos_flags(int *Eratos, int N)
{
    if (N <= 0) return;
    Eratos[0] = 0;
    if (N == 1) return;
    Eratos[1] = 0;

    for (int i = 2; i < N; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(N - i));
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(Eratos + i), vl);
        vbool32_t m = __riscv_vmsne_vx_i32m1_b32(v, 0, vl);
        vint32m1_t zeros = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t out = __riscv_vmerge_vxm_i32m1(zeros, 1, m, vl);
        __riscv_vse32_v_i32m1((int32_t *)(Eratos + i), out, vl);
        i += (int)vl;
    }
}
