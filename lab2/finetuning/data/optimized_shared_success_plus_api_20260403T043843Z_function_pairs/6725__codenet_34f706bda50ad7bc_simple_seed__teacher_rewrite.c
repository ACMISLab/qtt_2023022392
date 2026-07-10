/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6725
 * Dataset record id: teacher::codenet_34f706bda50ad7bc_simple_seed::grounded_direct_v1
 * sample_id: codenet_34f706bda50ad7bc_simple_seed
 * split: val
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
int fill_open_cells_distance(const char *maze, int *d, int h, int w) {
    int i = 0;
    int n = h * w;
    while (i < n) {
        if (*(maze + i) != 'X' && *(d + i) == -1) {
            *(d + i) = 0;
        }
        ++i;
    }
    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int fill_open_cells_distance(const char *maze, int *d, int h, int w)
{
    int n = h * w;
    const uint8_t *m = (const uint8_t *)maze;
    uint8_t *db = (uint8_t *)d;

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(n - i));

        vuint8m1_t vmaze = __riscv_vle8_v_u8m1(m + i, vl);
        vbool8_t m_open = __riscv_vmsne_vx_u8m1_b8(vmaze, (uint8_t)'X', vl);

        uint8_t *pd = db + (size_t)i * 4u;
        vuint8m1x4_t dseg = __riscv_vlseg4e8_v_u8m1x4((const uint8_t *)pd, vl);
        vuint8m1_t b0 = __riscv_vget_v_u8m1x4_u8m1(dseg, 0);
        vuint8m1_t b1 = __riscv_vget_v_u8m1x4_u8m1(dseg, 1);
        vuint8m1_t b2 = __riscv_vget_v_u8m1x4_u8m1(dseg, 2);
        vuint8m1_t b3 = __riscv_vget_v_u8m1x4_u8m1(dseg, 3);

        vbool8_t m0 = __riscv_vmseq_vx_u8m1_b8(b0, 0xFFu, vl);
        vbool8_t m1 = __riscv_vmseq_vx_u8m1_b8(b1, 0xFFu, vl);
        vbool8_t m2 = __riscv_vmseq_vx_u8m1_b8(b2, 0xFFu, vl);
        vbool8_t m3 = __riscv_vmseq_vx_u8m1_b8(b3, 0xFFu, vl);
        vbool8_t mneg1 = __riscv_vmand_mm_b8(m0, m1, vl);
        mneg1 = __riscv_vmand_mm_b8(mneg1, m2, vl);
        mneg1 = __riscv_vmand_mm_b8(mneg1, m3, vl);

        vbool8_t mcond = __riscv_vmand_mm_b8(mneg1, m_open, vl);
        vuint8m1_t z = __riscv_vmv_v_x_u8m1(0, vl);

        b0 = __riscv_vmerge_vvm_u8m1(b0, z, mcond, vl);
        b1 = __riscv_vmerge_vvm_u8m1(b1, z, mcond, vl);
        b2 = __riscv_vmerge_vvm_u8m1(b2, z, mcond, vl);
        b3 = __riscv_vmerge_vvm_u8m1(b3, z, mcond, vl);

        vuint8m1x4_t o = (vuint8m1x4_t){ b0, b1, b2, b3 };
        __riscv_vsseg4e8_v_u8m1x4((uint8_t *)pd, o, vl);

        i += (int)vl;
    }

    return 0;
}
