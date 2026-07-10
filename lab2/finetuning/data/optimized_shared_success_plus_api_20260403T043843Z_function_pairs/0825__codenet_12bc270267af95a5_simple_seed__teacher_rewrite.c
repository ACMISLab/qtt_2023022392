/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0825
 * Dataset record id: teacher::codenet_12bc270267af95a5_simple_seed::grounded_direct_v1
 * sample_id: codenet_12bc270267af95a5_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
 * profile_bucket: mat2d_int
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
void clear_negative_stage(int *stage, int H, int W){
    int idx = 0;
    int total = H * W;
    while (idx < total) {
        int v = stage[idx];
        stage[idx] = (v == -1) ? 0 : v;
        idx++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void clear_negative_stage(int *stage, int H, int W)
{
    int idx = 0;
    int total = H * W;

    while (idx < total) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(total - idx));
        int32_t *base = (int32_t *)(stage + idx);
        vint32m1_t v = __riscv_vle32_v_i32m1(base, vl);
        vbool32_t m = __riscv_vmseq_vx_i32m1_b32(v, -1, vl);
        v = __riscv_vmerge_vxm_i32m1(v, 0, m, vl);
        __riscv_vse32_v_i32m1(base, v, vl);
        idx += (int)vl;
    }
}
