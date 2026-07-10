/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6378
 * Dataset record id: teacher::codenet_971c6c096411a31d_simple_seed::skeleton_first_v1
 * sample_id: codenet_971c6c096411a31d_simple_seed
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
int count(const int *bit, const int *grid, int R, int C) {
    int ret = 0;
    for (int i = 0; i < C; ++i) {
        int tmp = 0;
        for (int j = 0; j < R; ++j) {
            int b = bit[j] != 0;
            int g = grid[j * C + i] != 0;
            if ((b && g) || (!b && !g)) {
                tmp++;
            }
        }
        ret += (tmp > (R - tmp)) ? tmp : (R - tmp);
    }
    return ret;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count(const int *bit, const int *grid, int R, int C)
{
    int ret = 0;

    for (int i = 0; i < C; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(C - i));
        vint32m1_t vtmp = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);

        for (int j = 0; j < R; ++j) {
            int b = (bit[j] != 0);
            const int32_t *rowp = (const int32_t *)(grid + j * C + i);
            vint32m1_t vgrid = __riscv_vle32_v_i32m1(rowp, vl);

            vbool32_t m = b ? __riscv_vmsne_vx_i32m1_b32(vgrid, 0, vl)
                            : __riscv_vmseq_vx_i32m1_b32(vgrid, 0, vl);

            vint32m1_t vind = __riscv_vmerge_vxm_i32m1(vzero, 1, m, vl);
            vtmp = __riscv_vadd_vv_i32m1(vtmp, vind, vl);
        }

        vint32m1_t vother = __riscv_vrsub_vx_i32m1(vtmp, R, vl);
        vint32m1_t vmaxv = __riscv_vmax_vv_i32m1(vtmp, vother, vl);
        vint32m1_t vsum0 = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vmaxv, vsum0, vl);
        ret += __riscv_vmv_x_s_i32m1_i32(vsum);

        i += (int)vl;
    }

    return ret;
}
