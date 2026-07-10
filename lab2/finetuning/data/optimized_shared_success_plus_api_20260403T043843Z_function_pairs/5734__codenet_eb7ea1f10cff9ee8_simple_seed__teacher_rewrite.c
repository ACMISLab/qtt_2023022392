/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5734
 * Dataset record id: teacher::codenet_eb7ea1f10cff9ee8_simple_seed::grounded_direct_v1
 * sample_id: codenet_eb7ea1f10cff9ee8_simple_seed
 * split: train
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
int init_distance_and_find(const char *cell, int *d, int H, int W, int search) {
    int found = -1;
    int total = H * W;
    for (int idx = 0; idx < total; ++idx) {
        d[idx] = 1000000000;
        if (cell[idx] == (char)(search + '0')) {
            found = idx;
        }
    }
    return found;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int init_distance_and_find(const char *cell, int *d, int H, int W, int search)
{
    int total = H * W;
    const char target = (char)(search + '0');

    if (total <= 0) {
        return -1;
    }

    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint32m1_t vmax = __riscv_vmv_v_x_i32m1(-1, vlmax);

    int idx = 0;
    while (idx < total) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(total - idx));
        __riscv_vse32_v_i32m1((int32_t *)(d + idx), __riscv_vmv_v_x_i32m1(1000000000, vl), vl);

        vuint8mf4_t vcell = __riscv_vle8_v_u8mf4((const uint8_t *)(cell + idx), vl);
        vbool32_t m = __riscv_vmseq_vx_u8mf4_b32(vcell, (uint8_t)target, vl);

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vind_u = __riscv_vadd_vx_u32m1(vid, (uint32_t)idx, vl);
        vint32m1_t vind = __riscv_vreinterpret_v_u32m1_i32m1(vind_u);

        vint32m1_t vneg1 = __riscv_vmv_v_x_i32m1(-1, vl);
        vint32m1_t vcand = __riscv_vmerge_vvm_i32m1(vneg1, vind, m, vl);
        vmax = __riscv_vmax_vv_i32m1_tu(vmax, vmax, vcand, vl);

        idx += (int)vl;
    }

    vint32m1_t red = __riscv_vredmax_vs_i32m1_i32m1(vmax, __riscv_vmv_v_x_i32m1(-1, vlmax), vlmax);
    return __riscv_vmv_x_s_i32m1_i32(red);
}
