/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4304
 * Dataset record id: teacher::codenet_a4fd66fb5dd6c139_simple_seed::grounded_direct_v1
 * sample_id: codenet_a4fd66fb5dd6c139_simple_seed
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
void revise(int h, const int *restrict flag, int *restrict a) {
    for (int i = 0, n = h * 5; i < n; ++i) {
        a[i] = flag[i] ? -1 : a[i];
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void revise(int h, const int *restrict flag, int *restrict a)
{
    int n = h * 5;
    if (n <= 0) return;

    for (int i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vflag = __riscv_vle32_v_i32m1((const int32_t *)(flag + i), vl);
        vbool32_t m = __riscv_vmsne_vx_i32m1_b32(vflag, 0, vl);

        vint32m1_t va = __riscv_vle32_v_i32m1((const int32_t *)(a + i), vl);
        vint32m1_t vneg1 = __riscv_vmv_v_x_i32m1(-1, vl);
        vint32m1_t vout = __riscv_vmerge_vvm_i32m1(va, vneg1, m, vl);
        __riscv_vse32_v_i32m1((int32_t *)(a + i), vout, vl);
        i += (int)vl;
    }
}
