/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6003
 * Dataset record id: teacher::codenet_24a01681b010ee8f_simple_seed::whitelist_strict_v1
 * sample_id: codenet_24a01681b010ee8f_simple_seed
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
void fall(const int *restrict B, int *restrict C, int H, int W) {
    for (int wi = 0; wi < W; ++wi) {
        int HI = H - 1;
        for (int hi = H - 1; hi >= 0; --hi) {
            int v = B[hi * W + wi];
            if (v > 0) {
                C[HI * W + wi] = v;
                --HI;
            }
        }
        for (int hi = HI; hi >= 0; --hi) {
            C[hi * W + wi] = 0;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void fall(const int *restrict B, int *restrict C, int H, int W)
{
    if (H <= 0 || W <= 0) return;

    size_t total = (size_t)H * (size_t)W;
    for (size_t idx = 0; idx < total;) {
        size_t vl = __riscv_vsetvl_e32m1(total - idx);
        __riscv_vse32_v_i32m1((int32_t *)C + idx, __riscv_vmv_v_x_i32m1(0, vl), vl);
        idx += vl;
    }

    ptrdiff_t stride = (ptrdiff_t)W * (ptrdiff_t)sizeof(int32_t);

    for (int wi = 0; wi < W; ++wi) {
        size_t pos = 0;
        for (int hi = 0; hi < H;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(H - hi));
            const int32_t *src = (const int32_t *)B + (size_t)hi * (size_t)W + (size_t)wi;
            vint32m1_t vb = __riscv_vlse32_v_i32m1(src, stride, vl);
            vbool32_t m = __riscv_vmsgt_vx_i32m1_b32(vb, 0, vl);
            pos += __riscv_vcpop_m_b32(m, vl);
            hi += (int)vl;
        }

        size_t out_row = (size_t)H - pos;
        for (int hi = 0; hi < H;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(H - hi));
            const int32_t *src = (const int32_t *)B + (size_t)hi * (size_t)W + (size_t)wi;
            vint32m1_t vb = __riscv_vlse32_v_i32m1(src, stride, vl);
            vbool32_t m = __riscv_vmsgt_vx_i32m1_b32(vb, 0, vl);
            size_t k = __riscv_vcpop_m_b32(m, vl);
            if (k) {
                vint32m1_t packed = __riscv_vcompress_vm_i32m1(vb, m, vl);
                int32_t *dst = (int32_t *)C + out_row * (size_t)W + (size_t)wi;
                __riscv_vsse32_v_i32m1(dst, stride, packed, k);
                out_row += k;
            }
            hi += (int)vl;
        }
    }
}
