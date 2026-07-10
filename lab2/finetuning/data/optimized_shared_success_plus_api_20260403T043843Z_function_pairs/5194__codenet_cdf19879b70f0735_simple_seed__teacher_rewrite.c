/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5194
 * Dataset record id: teacher::codenet_cdf19879b70f0735_simple_seed::grounded_direct_v1
 * sample_id: codenet_cdf19879b70f0735_simple_seed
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
void dfs(int n, const int *field, int *done) {
    for (int i = 0; i < n; ++i) {
        int f = field[i];
        int d = done[i];
        int mark = (f == 1) && (d == 0);
        done[i] = d | mark;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void dfs(int n, const int *field, int *done)
{
    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vint32m1_t vf = __riscv_vle32_v_i32m1((const int32_t *)(field + i), vl);
        vint32m1_t vd = __riscv_vle32_v_i32m1((const int32_t *)(done + i), vl);

        vbool32_t mf_eq1 = __riscv_vmseq_vx_i32m1_b32(vf, 1, vl);
        vbool32_t md_eq0 = __riscv_vmseq_vx_i32m1_b32(vd, 0, vl);
        vbool32_t mmark = __riscv_vmand_mm_b32(mf_eq1, md_eq0, vl);
        vint32m1_t vout = __riscv_vmerge_vxm_i32m1(vd, 1, mmark, vl);
        __riscv_vse32_v_i32m1((int32_t *)(done + i), vout, vl);

        i += (int)vl;
    }
}
