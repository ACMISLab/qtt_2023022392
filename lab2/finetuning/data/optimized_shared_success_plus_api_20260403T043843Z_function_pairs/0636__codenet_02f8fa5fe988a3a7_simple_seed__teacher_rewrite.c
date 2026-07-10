/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0636
 * Dataset record id: teacher::codenet_02f8fa5fe988a3a7_simple_seed::grounded_direct_v1
 * sample_id: codenet_02f8fa5fe988a3a7_simple_seed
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
void reverse_row(int *a, int cols, int x) {
    int base = x * cols;
    for (int i = 0; i < cols; ++i) {
        a[base + i] = !a[base + i];
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void reverse_row(int *a, int cols, int x)
{
    int base = x * cols;
    if (cols <= 0) return;

    int32_t *p = (int32_t *)(a + base);

    for (int i = 0; i < cols; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - i));
        vint32m1_t v = __riscv_vle32_v_i32m1(p + i, vl);
        vbool32_t nz = __riscv_vmsne_vx_i32m1_b32(v, 0, vl);
        vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
        vint32m1_t out = __riscv_vmerge_vxm_i32m1(vone, 0, nz, vl);
        __riscv_vse32_v_i32m1(p + i, out, vl);
        i += (int)vl;
    }
}
