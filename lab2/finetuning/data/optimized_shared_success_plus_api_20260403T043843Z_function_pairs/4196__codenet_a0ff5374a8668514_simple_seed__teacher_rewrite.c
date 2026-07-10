/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4196
 * Dataset record id: teacher::codenet_a0ff5374a8668514_simple_seed::grounded_direct_v1
 * sample_id: codenet_a0ff5374a8668514_simple_seed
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
int init_distance_and_collect(const int *field, int H, int W, int s, int *d, int *queue_idx) {
    int count = 0;
    int total = H * W;
    for (int idx = 0; idx < total; ++idx) {
        d[idx] = -1;
        if (field[idx] == s) {
            d[idx] = 0;
            queue_idx[count++] = idx;
        }
    }
    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int init_distance_and_collect(const int *field, int H, int W, int s, int *d, int *queue_idx)
{
    int count = 0;
    int total = H * W;
    if (total <= 0) return 0;

    size_t pos = 0;
    size_t ttotal = (size_t)total;
    while (pos < ttotal) {
        size_t vl = __riscv_vsetvl_e32m1(ttotal - pos);

        vint32m1_t vf = __riscv_vle32_v_i32m1((const int32_t *)(field + pos), vl);
        vbool32_t meq = __riscv_vmseq_vx_i32m1_b32(vf, s, vl);

        vint32m1_t vneg1 = __riscv_vmv_v_x_i32m1(-1, vl);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vd = __riscv_vmerge_vvm_i32m1(vneg1, vzero, meq, vl);
        __riscv_vse32_v_i32m1((int32_t *)(d + pos), vd, vl);

        size_t hits = __riscv_vcpop_m_b32(meq, vl);
        if (hits) {
            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            vuint32m1_t vabs = __riscv_vadd_vx_u32m1(vid, (uint32_t)pos, vl);

            vuint32m1_t vio = __riscv_viota_m_u32m1(meq, vl);
            vuint32m1_t voff = __riscv_vadd_vx_u32m1(vio, (uint32_t)count, vl);
            voff = __riscv_vsll_vx_u32m1(voff, 2, vl);

            __riscv_vsoxei32_v_u32m1_m(meq, (uint32_t *)queue_idx, voff, vabs, vl);
            count += (int)hits;
        }

        pos += vl;
    }
    return count;
}
