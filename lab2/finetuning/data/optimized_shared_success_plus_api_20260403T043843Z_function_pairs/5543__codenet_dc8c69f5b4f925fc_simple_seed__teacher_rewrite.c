/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5543
 * Dataset record id: teacher::codenet_dc8c69f5b4f925fc_simple_seed::grounded_direct_v1
 * sample_id: codenet_dc8c69f5b4f925fc_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
int simple_seed(int *restrict field, int width, int nx, int ny, char cmd, int move) {
    int sx = 0;
    int sy = -1;
    if (cmd == 'E') {
        sx = 1;
        sy = 0;
    } else if (cmd == 'S') {
        sx = 0;
        sy = 1;
    } else if (cmd == 'W') {
        sx = -1;
        sy = 0;
    }

    int ret = 0;
    while (move--) {
        nx += sx;
        ny += sy;
        int idx = ny * width + nx;
        int v = field[idx];
        int hit = (v == 1);
        ret += hit;
        field[idx] = hit ? 0 : v;
    }

    return ret;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed(int *restrict field, int width, int nx, int ny, char cmd, int move)
{
    int sx = 0;
    int sy = -1;
    if (cmd == 'E') {
        sx = 1;
        sy = 0;
    } else if (cmd == 'S') {
        sx = 0;
        sy = 1;
    } else if (cmd == 'W') {
        sx = -1;
        sy = 0;
    }

    int ret = 0;

    if (move > 0) {
        int delta = sy * width + sx;
        long idx0 = (long)(ny + sy) * (long)width + (long)(nx + sx);
        int32_t *base0 = (int32_t *)field + idx0;
        ptrdiff_t byte_stride = (ptrdiff_t)delta * (ptrdiff_t)sizeof(int32_t);

        size_t vl = __riscv_vsetvl_e32m1((size_t)move);
        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vint32m1_t vcount = __riscv_vmv_v_x_i32m1(0, vl);

        for (int idx = 0; idx < move; idx += (int)vl) {
            size_t remaining = (size_t)(move - idx);
            vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vid, (unsigned int)remaining, vl);
            int32_t *base = base0 + (long)idx * (long)delta;

            vint32m1_t v = __riscv_vlse32_v_i32m1_m(m, (const int32_t *)base, byte_stride, vl);
            vbool32_t mhit = __riscv_vmseq_vx_i32m1_b32(v, 1, vl);
            vbool32_t mhit_valid = __riscv_vmand_mm_b32(m, mhit, vl);
            vcount = __riscv_vadd_vx_i32m1_m(mhit_valid, vcount, 1, vl);

            vint32m1_t out = __riscv_vmerge_vxm_i32m1(v, 0, mhit_valid, vl);
            __riscv_vsse32_v_i32m1_m(m, base, byte_stride, out, vl);
        }

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vcount, vzero, vl);
        ret = __riscv_vmv_x_s_i32m1_i32(vsum);
        return ret;
    }

    while (move--) {
        nx += sx;
        ny += sy;
        int idx = ny * width + nx;
        int v = field[idx];
        int hit = (v == 1);
        ret += hit;
        field[idx] = hit ? 0 : v;
    }

    return ret;
}
