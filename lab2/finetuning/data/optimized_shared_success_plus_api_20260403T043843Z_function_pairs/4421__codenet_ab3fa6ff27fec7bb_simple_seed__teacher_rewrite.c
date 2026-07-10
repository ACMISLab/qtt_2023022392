/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4421
 * Dataset record id: teacher::codenet_ab3fa6ff27fec7bb_simple_seed::grounded_direct_v1
 * sample_id: codenet_ab3fa6ff27fec7bb_simple_seed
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
int count_one(const int *b, int r, int cols, int n) {
    int count = 0;
    for (int j = 0; j < r; ++j) {
        if (b[j * cols + n]) {
            ++count;
        }
    }
    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_one(const int *b, int r, int cols, int n) {
    if (r <= 0) {
        return 0;
    }

    size_t vl = __riscv_vsetvl_e32m1((size_t)r);
    vuint32m1_t acc = __riscv_vmv_v_x_u32m1(0, vl);
    ptrdiff_t stride = (ptrdiff_t)cols * (ptrdiff_t)sizeof(int32_t);

    int j = 0;
    while (j < r) {
        uint32_t remaining = (uint32_t)(r - j);
        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vbool32_t inrange = __riscv_vmsltu_vx_u32m1_b32(vid, remaining, vl);

        const int32_t *p = (const int32_t *)(b + (ptrdiff_t)j * (ptrdiff_t)cols + (ptrdiff_t)n);
        vint32m1_t v = __riscv_vlse32_v_i32m1_m(inrange, p, stride, vl);
        vbool32_t nz = __riscv_vmsne_vx_i32m1_b32(v, 0, vl);
        nz = __riscv_vmand_mm_b32(nz, inrange, vl);
        acc = __riscv_vadd_vx_u32m1_m(nz, acc, 1, vl);

        j += (int)vl;
    }

    vuint32m1_t vsum = __riscv_vredsum_vs_u32m1_u32m1(acc, __riscv_vmv_v_x_u32m1(0, vl), vl);
    uint32_t out = 0;
    __riscv_vse32_v_u32m1(&out, vsum, 1);
    return (int)out;
}
