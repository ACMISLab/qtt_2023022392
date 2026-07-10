/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2268
 * Dataset record id: teacher::codenet_52185ac2362776ec_simple_seed::grounded_direct_v1
 * sample_id: codenet_52185ac2362776ec_simple_seed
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
int isGo(int x, int y, const int *close_x, const int *close_y, int close_num) {
    int blocked = 0;
    for (int i = 0; i < close_num; ++i) {
        blocked |= ((*(close_x + i) == x) && (*(close_y + i) == y));
    }
    return blocked ? 0 : 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int isGo(int x, int y, const int *close_x, const int *close_y, int close_num)
{
    if (close_num <= 0) {
        return 1;
    }

    size_t vl = __riscv_vsetvl_e32m1((size_t)close_num);
    vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
    vbool32_t any = __riscv_vmseq_vx_i32m1_b32(vzero, (int32_t)1, vl);

    for (int i = 0; i < close_num; i += (int)vl) {
        int remaining = close_num - i;
        vbool32_t mact = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)remaining, vl);

        const int32_t *px = (const int32_t *)(close_x + i);
        const int32_t *py = (const int32_t *)(close_y + i);

        vint32m1_t vx = __riscv_vle32_v_i32m1_m(mact, px, vl);
        vint32m1_t vy = __riscv_vle32_v_i32m1_m(mact, py, vl);

        vbool32_t mx = __riscv_vmseq_vx_i32m1_b32(vx, (int32_t)x, vl);
        vbool32_t my = __riscv_vmseq_vx_i32m1_b32(vy, (int32_t)y, vl);
        vbool32_t m = __riscv_vmand_mm_b32(mx, my, vl);
        m = __riscv_vmand_mm_b32(m, mact, vl);

        any = __riscv_vmor_mm_b32(any, m, vl);
    }

    return (__riscv_vcpop_m_b32(any, vl) != 0) ? 0 : 1;
}
