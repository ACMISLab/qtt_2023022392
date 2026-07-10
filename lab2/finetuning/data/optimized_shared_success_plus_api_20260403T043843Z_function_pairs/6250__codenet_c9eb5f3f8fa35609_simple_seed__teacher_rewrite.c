/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6250
 * Dataset record id: teacher::codenet_c9eb5f3f8fa35609_simple_seed::whitelist_strict_v1
 * sample_id: codenet_c9eb5f3f8fa35609_simple_seed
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
int collapse_down_step(int h, int w, int *restrict m) {
    int hit = 0;
    for (int y = h - 1; y > 0; --y) {
        int row = y * w;
        int prev = row - w;
        for (int x = 0; x < w; ++x) {
            int i = row + x;
            int j = prev + x;
            int src = m[j];
            int dst = m[i];
            int move = (dst == 0 && src != 0);
            hit |= move;
            m[i] = move ? src : dst;
            m[j] = move ? 0 : src;
        }
    }
    return hit;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int collapse_down_step(int h, int w, int *restrict m)
{
    int hit = 0;
    if (h <= 1 || w <= 0) {
        return 0;
    }

    for (int y = h - 1; y > 0; --y) {
        const int row = y * w;
        const int prev = row - w;

        for (int x = 0; x < w; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(w - x));

            int32_t *dstp = (int32_t *)(m + row + x);
            int32_t *srcp = (int32_t *)(m + prev + x);

            vint32m1_t vsrc = __riscv_vle32_v_i32m1(srcp, vl);
            vint32m1_t vdst = __riscv_vle32_v_i32m1(dstp, vl);

            vbool32_t dst_zero = __riscv_vmseq_vx_i32m1_b32(vdst, 0, vl);
            vbool32_t src_nz = __riscv_vmsne_vx_i32m1_b32(vsrc, 0, vl);
            vbool32_t move = __riscv_vmand_mm_b32(dst_zero, src_nz, vl);

            if (!hit) {
                long first = __riscv_vfirst_m_b32(move, vl);
                if (first >= 0) {
                    hit = 1;
                }
            }

            vint32m1_t new_dst = __riscv_vmerge_vvm_i32m1(vdst, vsrc, move, vl);
            vbool32_t keep = __riscv_vmnot_m_b32(move, vl);
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t new_src = __riscv_vmerge_vvm_i32m1(vzero, vsrc, keep, vl);

            __riscv_vse32_v_i32m1(dstp, new_dst, vl);
            __riscv_vse32_v_i32m1(srcp, new_src, vl);

            x += (int)vl;
        }
    }

    return hit;
}
