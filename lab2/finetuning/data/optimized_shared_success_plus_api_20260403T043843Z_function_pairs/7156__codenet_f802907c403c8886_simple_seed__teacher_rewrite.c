/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7156
 * Dataset record id: teacher::codenet_f802907c403c8886_simple_seed::grounded_direct_v1
 * sample_id: codenet_f802907c403c8886_simple_seed
 * split: val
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
void distribute_zan(int n, int *restrict ko, int zan) {
    if (n <= 0 || ko == 0) {
        return;
    }

    int judge = 0;
    while (judge == 0) {
        int q = zan / n;
        for (int i = 0; i < n; ++i) {
            ko[i] += q;
        }

        zan -= q * n;

        for (int i = 0; i < n; ++i) {
            ko[i] += (i < zan) ? 1 : 0;
        }

        zan = 0;
        judge = 1;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void distribute_zan(int n, int *restrict ko, int zan)
{
    if (n <= 0 || ko == 0) {
        return;
    }

    int q = zan / n;
    int rem = zan - q * n;

    int32_t *p = (int32_t *)ko;

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(p + i), vl);
        v = __riscv_vadd_vx_i32m1(v, (int32_t)q, vl);
        if (rem > 0) {
            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            vuint32m1_t pos = __riscv_vadd_vx_u32m1(vid, (uint32_t)i, vl);
            vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(pos, (uint32_t)rem, vl);
            vint32m1_t v1 = __riscv_vadd_vx_i32m1(v, 1, vl);
            v = __riscv_vmerge_vvm_i32m1(v, v1, m, vl);
        }
        __riscv_vse32_v_i32m1(p + i, v, vl);
        i += (int)vl;
    }
}
