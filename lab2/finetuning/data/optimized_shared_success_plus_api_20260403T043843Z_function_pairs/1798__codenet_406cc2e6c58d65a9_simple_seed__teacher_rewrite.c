/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1798
 * Dataset record id: teacher::codenet_406cc2e6c58d65a9_simple_seed::grounded_direct_v1
 * sample_id: codenet_406cc2e6c58d65a9_simple_seed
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
void adjust_y_from_ebuf(const int *e, int *y, int n) {
    int i = 0;
    while (i < n) {
        int ebuf = e[i] - i * i * i;
        int yi = y[i];
        int sq = yi * yi;
        yi += (sq < ebuf);
        yi -= (sq > ebuf);
        y[i] = yi;
        ++i;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void adjust_y_from_ebuf(const int *e, int *y, int n)
{
    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vint32m1_t ve = __riscv_vle32_v_i32m1((const int32_t *)(e + i), vl);
        vint32m1_t vy = __riscv_vle32_v_i32m1((const int32_t *)(y + i), vl);

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vid = __riscv_vadd_vx_u32m1(vid, (uint32_t)i, vl);
        vint32m1_t idx = __riscv_vreinterpret_v_u32m1_i32m1(vid);

        vint32m1_t idx2 = __riscv_vmul_vv_i32m1(idx, idx, vl);
        vint32m1_t cube = __riscv_vmul_vv_i32m1(idx2, idx, vl);

        vint32m1_t ebuf = __riscv_vsub_vv_i32m1(ve, cube, vl);
        vint32m1_t sq = __riscv_vmul_vv_i32m1(vy, vy, vl);

        vbool32_t m_lt = __riscv_vmslt_vv_i32m1_b32(sq, ebuf, vl);
        vbool32_t m_gt = __riscv_vmslt_vv_i32m1_b32(ebuf, sq, vl);

        vy = __riscv_vadd_vx_i32m1_m(m_lt, vy, 1, vl);
        vy = __riscv_vsub_vx_i32m1_m(m_gt, vy, 1, vl);

        __riscv_vse32_v_i32m1((int32_t *)(y + i), vy, vl);

        i += (int)vl;
    }
}
