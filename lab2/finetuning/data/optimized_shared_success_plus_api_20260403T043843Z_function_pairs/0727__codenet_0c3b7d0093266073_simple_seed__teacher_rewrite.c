/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0727
 * Dataset record id: teacher::codenet_0c3b7d0093266073_simple_seed::grounded_direct_v1
 * sample_id: codenet_0c3b7d0093266073_simple_seed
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
int clear_neighbors(int *map, int rows, int cols, int y, int x) {
    int changed = 0;
    for (int k = 0; k < 9; ++k) {
        int dy = k / 3 - 1;
        int dx = k % 3 - 1;
        int ny = y + dy;
        int nx = x + dx;
        if (k != 4 && ny >= 0 && ny < rows && nx >= 0 && nx < cols) {
            int idx = ny * cols + nx;
            int v = map[idx];
            if (v != 0) {
                map[idx] = 0;
                changed += 1;
            }
        }
    }
    return changed;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int clear_neighbors(int *map, int rows, int cols, int y, int x)
{
    if (rows <= 0 || cols <= 0) {
        return 0;
    }

    size_t vl = __riscv_vsetvl_e32m1(3);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
    vuint32m1_t vid = __riscv_vid_v_u32m1(vl);

    for (int dy = -1; dy <= 1; ++dy) {
        int ny = y + dy;
        if ((unsigned)ny >= (unsigned)rows) {
            continue;
        }

        int nx0 = x - 1;
        int nx1 = x + 1;
        if (nx0 < 0) nx0 = 0;
        if (nx1 >= cols) nx1 = cols - 1;
        if (nx0 > nx1) {
            continue;
        }

        uint32_t n = (uint32_t)(nx1 - nx0 + 1);
        vbool32_t mask_valid = __riscv_vmsltu_vx_u32m1_b32(vid, n, vl);

        int32_t *base = (int32_t *)(map + ny * cols + nx0);
        vint32m1_t vorig = __riscv_vle32_v_i32m1_m(mask_valid, (const int32_t *)base, vl);

        vbool32_t mask_center;
        if (dy == 0 && x >= nx0 && x <= nx1) {
            uint32_t center_lane = (uint32_t)(x - nx0);
            mask_center = __riscv_vmseq_vx_u32m1_b32(vid, center_lane, vl);
            vint32m1_t vcnt = __riscv_vmerge_vxm_i32m1(vorig, 0, mask_center, vl);
            vbool32_t mask_nz = __riscv_vmsne_vx_i32m1_b32(vcnt, 0, vl);
            vint32m1_t inc = __riscv_vmerge_vxm_i32m1(vzero, 1, mask_nz, vl);
            vacc = __riscv_vadd_vv_i32m1_m(mask_valid, vacc, inc, vl);

            __riscv_vse32_v_i32m1_m(mask_valid, base, vzero, vl);
            __riscv_vse32_v_i32m1_m(mask_center, base, vorig, vl);
        } else {
            vbool32_t mask_nz = __riscv_vmsne_vx_i32m1_b32(vorig, 0, vl);
            vint32m1_t inc = __riscv_vmerge_vxm_i32m1(vzero, 1, mask_nz, vl);
            vacc = __riscv_vadd_vv_i32m1_m(mask_valid, vacc, inc, vl);

            __riscv_vse32_v_i32m1_m(mask_valid, base, vzero, vl);
        }
    }

    vint32m1_t vres = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vl);
    int32_t changed;
    __riscv_vse32_v_i32m1(&changed, vres, 1);
    return (int)changed;
}
