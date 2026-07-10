/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5814
 * Dataset record id: teacher::codenet_f33db71475d1e7fe_simple_seed::grounded_direct_v1
 * sample_id: codenet_f33db71475d1e7fe_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
void mark_x_cells(int h, int w, const char *map, int *vis) {
    int n = h * w;
    for (int i = 0; i < n; ++i) {
        vis[i] = (map[i] == 'X') ? 1 : 0;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void mark_x_cells(int h, int w, const char *map, int *vis)
{
    int n = h * w;
    const uint8_t *mp = (const uint8_t *)map;
    int32_t *vp = (int32_t *)vis;

    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vuint8mf4_t vb = __riscv_vle8_v_u8mf4(mp + i, vl);
        vuint32m1_t v32 = __riscv_vzext_vf4_u32m1(vb, vl);
        vbool32_t is_x = __riscv_vmseq_vx_u32m1_b32(v32, (uint32_t)'X', vl);

        vint32m1_t vout =
            __riscv_vmerge_vxm_i32m1(__riscv_vmv_v_x_i32m1(0, vl), 1, is_x, vl);
        __riscv_vse32_v_i32m1(vp + i, vout, vl);
        i += (int)vl;
    }
}
