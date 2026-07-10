/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5166
 * Dataset record id: teacher::codenet_cc7442a139c1e385_simple_seed::grounded_direct_v1
 * sample_id: codenet_cc7442a139c1e385_simple_seed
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
_Bool apply_gravity_step(int H, int W, int *restrict puzzle)
{
    _Bool flg = 0;
    if (H <= 1 || W <= 0) {
        return flg;
    }

    int limit = (H - 1) * W;
    for (int idx = 0; idx < limit; ++idx) {
        int below = idx + W;
        if (puzzle[below] == -1 && puzzle[idx] != -1) {
            puzzle[below] = puzzle[idx];
            puzzle[idx] = -1;
            flg = 1;
        }
    }
    return flg;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
_Bool apply_gravity_step(int H, int W, int *restrict puzzle)
{
    _Bool flg = 0;
    if (H <= 1 || W <= 0) {
        return flg;
    }
    const int32_t neg1 = (int32_t)-1;

    for (int r = 0; r < H - 1; ++r) {
        int32_t *cur = (int32_t *)(puzzle + r * W);
        int32_t *below = cur + W;

        int c = 0;
        while (c < W) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(W - c));

            vint32m1_t vcur = __riscv_vle32_v_i32m1(cur + c, vl);
            vint32m1_t vbelow = __riscv_vle32_v_i32m1(below + c, vl);

            vbool32_t mbelow_empty = __riscv_vmseq_vx_i32m1_b32(vbelow, neg1, vl);
            vbool32_t mcur_filled = __riscv_vmsne_vx_i32m1_b32(vcur, neg1, vl);
            vbool32_t mmove = __riscv_vmand_mm_b32(mbelow_empty, mcur_filled, vl);

            vint32m1_t vbelow_new = __riscv_vmerge_vvm_i32m1(vbelow, vcur, mmove, vl);
            vint32m1_t vcur_new = __riscv_vmerge_vxm_i32m1(vcur, neg1, mmove, vl);

            __riscv_vse32_v_i32m1(below + c, vbelow_new, vl);
            __riscv_vse32_v_i32m1(cur + c, vcur_new, vl);

            if (!flg) {
                flg = (__riscv_vcpop_m_b32(mmove, vl) != 0);
            }
            c += (int)vl;
        }
    }

    return flg;
}
