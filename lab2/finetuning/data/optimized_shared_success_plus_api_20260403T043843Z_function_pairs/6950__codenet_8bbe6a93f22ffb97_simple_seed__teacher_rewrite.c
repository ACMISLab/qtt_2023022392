/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6950
 * Dataset record id: teacher::codenet_8bbe6a93f22ffb97_simple_seed::grounded_direct_v1
 * sample_id: codenet_8bbe6a93f22ffb97_simple_seed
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
void count(int *c) {
    for (int x = 0; x < 1024; x++) {
        for (int i = 0; i < 10; i++) {
            c[x] += (x >> i) & 1;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void count(int *c)
{
    if (c == 0) return;

    for (int x = 0; x < 1024;) {
        const size_t vl = __riscv_vsetvl_e32m1((size_t)(1024 - x));

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vx = __riscv_vadd_vx_u32m1(vid, (uint32_t)x, vl);

        vuint32m1_t vpop = __riscv_vmv_v_x_u32m1(0, vl);
        for (int i = 0; i < 10; ++i) {
            vuint32m1_t vsh = __riscv_vsrl_vx_u32m1(vx, (uint32_t)i, vl);
            vuint32m1_t vbit = __riscv_vand_vx_u32m1(vsh, 1u, vl);
            vpop = __riscv_vadd_vv_u32m1(vpop, vbit, vl);
        }

        vint32m1_t vc = __riscv_vle32_v_i32m1((const int32_t *)(c + x), vl);
        vint32m1_t vpop_i = __riscv_vreinterpret_v_u32m1_i32m1(vpop);
        vc = __riscv_vadd_vv_i32m1(vc, vpop_i, vl);
        __riscv_vse32_v_i32m1((int32_t *)(c + x), vc, vl);

        x += (int)vl;
    }
}
