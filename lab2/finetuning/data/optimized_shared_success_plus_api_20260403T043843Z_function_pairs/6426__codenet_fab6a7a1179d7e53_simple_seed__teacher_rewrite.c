/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6426
 * Dataset record id: teacher::codenet_fab6a7a1179d7e53_simple_seed::skeleton_first_v1
 * sample_id: codenet_fab6a7a1179d7e53_simple_seed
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
void mark_hit_if_equal(int *hit, const int *gx, const int *gy, int n, int x, int y) {
    for (int i = 0; i < n; ++i) {
        int match = (hit[i] == 0) & (gx[i] == x) & (gy[i] == y);
        hit[i] = hit[i] | match;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void mark_hit_if_equal(int *hit, const int *gx, const int *gy, int n, int x, int y)
{
    const int32_t xi = (int32_t)x;
    const int32_t yi = (int32_t)y;
    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vint32m1_t vhit = __riscv_vle32_v_i32m1((const int32_t *)(hit + i), vl);
        vint32m1_t vgx  = __riscv_vle32_v_i32m1((const int32_t *)(gx + i), vl);
        vint32m1_t vgy  = __riscv_vle32_v_i32m1((const int32_t *)(gy + i), vl);

        vbool32_t m_hit0 = __riscv_vmseq_vx_i32m1_b32(vhit, 0, vl);
        vbool32_t m_gx   = __riscv_vmseq_vx_i32m1_b32(vgx, xi, vl);
        vbool32_t m_gy   = __riscv_vmseq_vx_i32m1_b32(vgy, yi, vl);

        vbool32_t m = __riscv_vmand_mm_b32(m_hit0, m_gx, vl);
        m = __riscv_vmand_mm_b32(m, m_gy, vl);

        vint32m1_t vout = __riscv_vmerge_vxm_i32m1(vhit, 1, m, vl);
        __riscv_vse32_v_i32m1((int32_t *)(hit + i), vout, vl);

        i += (int)vl;
    }
}
