/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0682
 * Dataset record id: teacher::codenet_07e756efbd0df2b8_simple_seed::grounded_direct_v1
 * sample_id: codenet_07e756efbd0df2b8_simple_seed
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
int vote_column_score(const unsigned char *bits, int r, int c) {
    int count = 0;
    for (int j = 0; j < c; ++j) {
        int ones = 0;
        for (int k = 0; k < r; ++k) {
            ones += bits[k * c + j] != 0;
        }
        count += (ones * 2 >= r) ? ones : (r - ones);
    }
    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int vote_column_score(const unsigned char *bits, int r, int c)
{
    if (r <= 0 || c <= 0) {
        return 0;
    }

    size_t vlmax = __riscv_vsetvl_e32m4((size_t)c);
    vuint32m4_t vtotal = __riscv_vmv_v_x_u32m4(0, vlmax);

    for (int j = 0; j < c; ) {
        size_t vl = __riscv_vsetvl_e32m4((size_t)(c - j));
        vuint32m4_t vacc = __riscv_vmv_v_x_u32m4(0, vl);

        for (int k = 0; k < r; ++k) {
            const unsigned char *rowp = bits + (size_t)k * (size_t)c + (size_t)j;
            vuint8m1_t vb = __riscv_vle8_v_u8m1(rowp, vl);
            vbool8_t m = __riscv_vmsne_vx_u8m1_b8(vb, 0, vl);
            vacc = __riscv_vadd_vx_u32m4_m(m, vacc, 1, vl);
        }

        vuint32m4_t vr = __riscv_vmv_v_x_u32m4((uint32_t)r, vl);
        vuint32m4_t vtwos = __riscv_vsll_vx_u32m4(vacc, 1, vl);
        vbool8_t maj = __riscv_vmsleu_vv_u32m4_b8(vr, vtwos, vl);
        vuint32m4_t r_minus = __riscv_vsub_vv_u32m4(vr, vacc, vl);
        vuint32m4_t vvote = __riscv_vmerge_vvm_u32m4(r_minus, vacc, maj, vl);
        vtotal = __riscv_vadd_vv_u32m4(vtotal, vvote, vl);

        j += (int)vl;
    }

    vuint32m1_t vzero = __riscv_vmv_v_x_u32m1(0, 1);
    vuint32m1_t vsum = __riscv_vredsum_vs_u32m4_u32m1(vtotal, vzero, vlmax);
    return (int)__riscv_vmv_x_s_u32m1_u32(vsum);
}
