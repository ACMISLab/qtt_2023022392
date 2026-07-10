/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2375
 * Dataset record id: teacher::codenet_563c3ab596e7c922_simple_seed::grounded_direct_v1
 * sample_id: codenet_563c3ab596e7c922_simple_seed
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
void compact_positive_columns(int H, int W, const int *restrict B, int *restrict C, unsigned char *restrict used) {
    for (int wi = 0; wi < W; ++wi) {
        int HI = H - 1;
        for (int hi = H - 1; hi >= 0; --hi) {
            int src = hi * W + wi;
            used[src] = 0;
            int v = B[src];
            if (v > 0) {
                int dst = HI * W + wi;
                C[dst] = v;
                used[dst] = 1;
                --HI;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void compact_positive_columns(int H, int W, const int *restrict B, int *restrict C,
                              unsigned char *restrict used)
{
    if (H <= 0 || W <= 0) return;

    int HI[W];
    int w0 = 0;
    while (w0 < W) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(W - w0));
        vint32m1_t vinit = __riscv_vmv_v_x_i32m1(H - 1, vl);
        __riscv_vse32_v_i32m1((int32_t *)(HI + w0), vinit, vl);
        w0 += (int)vl;
    }

    for (int hi = H - 1; hi >= 0; --hi) {
        unsigned char *used_row = used + (ptrdiff_t)hi * W;

        int c0 = 0;
        while (c0 < W) {
            size_t vl8 = __riscv_vsetvl_e8m1((size_t)(W - c0));
            vuint8m1_t v0 = __riscv_vmv_v_x_u8m1(0, vl8);
            __riscv_vse8_v_u8m1((uint8_t *)(used_row + c0), v0, vl8);
            c0 += (int)vl8;
        }

        const int *B_row = B + (ptrdiff_t)hi * W;

        int col = 0;
        while (col < W) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(W - col));

            vint32m1_t vB = __riscv_vle32_v_i32m1((const int32_t *)(B_row + col), vl);
            vbool32_t mpos = __riscv_vmsgt_vx_i32m1_b32(vB, 0, vl);

            vint32m1_t vHI = __riscv_vle32_v_i32m1((const int32_t *)(HI + col), vl);

            vuint32m1_t vseq = __riscv_vid_v_u32m1(vl);
            vuint32m1_t vcol = __riscv_vadd_vx_u32m1(vseq, (uint32_t)col, vl);

            vuint32m1_t vHI_u = __riscv_vreinterpret_v_i32m1_u32m1(vHI);
            vuint32m1_t vdst = __riscv_vmul_vx_u32m1(vHI_u, (uint32_t)W, vl);
            vdst = __riscv_vadd_vv_u32m1(vdst, vcol, vl);

            vuint32m1_t vdst_bytes = __riscv_vmul_vx_u32m1(vdst, (uint32_t)sizeof(int32_t), vl);
            __riscv_vsuxei32_v_i32m1_m(mpos, (int32_t *)C, vdst_bytes, vB, vl);

            vuint8mf4_t vone = __riscv_vmv_v_x_u8mf4(1, vl);
            __riscv_vsuxei32_v_u8mf4_m(mpos, (uint8_t *)used, vdst, vone, vl);

            vHI = __riscv_vsub_vx_i32m1_m(mpos, vHI, 1, vl);
            __riscv_vse32_v_i32m1((int32_t *)(HI + col), vHI, vl);

            col += (int)vl;
        }
    }
}
