/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5570
 * Dataset record id: teacher::codenet_dec5a083a508c81e_simple_seed::grounded_direct_v1
 * sample_id: codenet_dec5a083a508c81e_simple_seed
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
void mark_equal_runs_over2_len5(const int *A, int H, unsigned char *rm) {
    int ct = 1;
    for (int idx = 0; idx < H * 5; ++idx) {
        int col = idx % 5;
        int same_prev = (col > 0) && (A[idx] == A[idx - 1]);
        ct = same_prev ? (ct + 1) : 1;
        rm[idx] = (unsigned char)(ct > 2);
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void mark_equal_runs_over2_len5(const int *A, int H, unsigned char *rm)
{
#include <stddef.h>
#include <stdint.h>
#include <riscv_vector.h>

    const long strideA = 5 * (long)sizeof(int32_t);
    const long strideRm = 5;
    int r = 0;

    for (; r < H; ) {
        size_t vl = __riscv_vsetvl_e32m4((size_t)(H - r));
        const int32_t *baseA = (const int32_t *)(A + r * 5);
        uint8_t *baseRm = (uint8_t *)(rm + r * 5);

        vint32m4_t vprev = __riscv_vlse32_v_i32m4(baseA + 0, strideA, vl);
        vint32m4_t vones32 = __riscv_vmv_v_x_i32m4(1, vl);
        vint32m4_t vct = vones32;

        vuint8m1_t vzero = __riscv_vmv_v_x_u8m1(0, vl);
        vuint8m1_t vone = __riscv_vmv_v_x_u8m1(1, vl);
        __riscv_vsse8_v_u8m1(baseRm + 0, strideRm, vzero, vl);

        for (int col = 1; col < 5; ++col) {
            vint32m4_t vcur = __riscv_vlse32_v_i32m4(baseA + col, strideA, vl);
            vbool8_t meq = __riscv_vmseq_vv_i32m4_b8(vcur, vprev, vl);
            vint32m4_t vctp1 = __riscv_vadd_vx_i32m4(vct, 1, vl);
            vct = __riscv_vmerge_vvm_i32m4(vones32, vctp1, meq, vl);

            vbool8_t mgt2 = __riscv_vmsgt_vx_i32m4_b8(vct, 2, vl);
            vuint8m1_t vout = __riscv_vmerge_vvm_u8m1(vzero, vone, mgt2, vl);
            __riscv_vsse8_v_u8m1(baseRm + col, strideRm, vout, vl);
            vprev = vcur;
        }

        r += (int)vl;
    }
}
