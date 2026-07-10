/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6305
 * Dataset record id: teacher::codenet_290204a04dc15e3f_simple_seed::skeleton_first_v1
 * sample_id: codenet_290204a04dc15e3f_simple_seed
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
int check_y(int x, int y, int max, int stride, const unsigned char *restrict grid) {
    int count = 0;
    for (int yy = y; yy < 2 * max; ++yy) {
        count = grid[yy * stride + x] ? yy : count;
    }
    return count - y;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int check_y(int x, int y, int max, int stride, const unsigned char *restrict grid)
{
    int end = 2 * max;
    int yy = y;

    if (yy >= end) {
        return -y;
    }

    size_t vl_init = __riscv_vsetvl_e32m1((size_t)(end - yy));
    vuint32m1_t acc = __riscv_vmv_v_x_u32m1(0u, vl_init);

    while (yy < end) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(end - yy));

        const unsigned char *base = grid + (ptrdiff_t)(yy * stride + x);
        vuint8mf4_t gv = __riscv_vlse8_v_u8mf4(base, (ptrdiff_t)stride, vl);
        vbool32_t nz = __riscv_vmsne_vx_u8mf4_b32(gv, 0, vl);

        vuint32m1_t idx = __riscv_vadd_vx_u32m1(__riscv_vid_v_u32m1(vl), (unsigned int)yy, vl);
        vuint32m1_t z = __riscv_vmv_v_x_u32m1(0u, vl);
        vuint32m1_t idx_masked = __riscv_vmerge_vvm_u32m1(z, idx, nz, vl);
        acc = __riscv_vmaxu_vv_u32m1(acc, idx_masked, vl);

        yy += (int)vl;
    }

    unsigned int tmp[vl_init];
    __riscv_vse32_v_u32m1(tmp, acc, vl_init);
    unsigned int best = 0;
    for (size_t i = 0; i < vl_init; ++i) {
        if (tmp[i] > best) {
            best = tmp[i];
        }
    }

    return (int)best - y;
}
