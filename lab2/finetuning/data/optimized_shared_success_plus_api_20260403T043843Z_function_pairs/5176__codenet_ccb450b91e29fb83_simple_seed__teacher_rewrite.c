/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5176
 * Dataset record id: teacher::codenet_ccb450b91e29fb83_simple_seed::grounded_direct_v1
 * sample_id: codenet_ccb450b91e29fb83_simple_seed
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
int compute_score(int W, int H, const unsigned char *restrict marked, const int *restrict stage, int *restrict freq) {
    for (int k = 0; k < 10; ++k) {
        freq[k] = 0;
    }

    if (W <= 0 || H <= 0) {
        return 0;
    }

    int score = 0;
    int total = W * H;
    for (int i = 0; i < total; ++i) {
        int m = (marked[i] != 0);
        int s = stage[i];
        freq[s] += m;
        score += m;
    }

    return score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int compute_score(int W, int H, const unsigned char *restrict marked, const int *restrict stage, int *restrict freq)
{
    for (int k = 0; k < 10; ++k) {
        freq[k] = 0;
    }

    if (W <= 0 || H <= 0) {
        return 0;
    }

    int total = W * H;
    if (total <= 0) {
        return 0;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)total);
    vint32m1_t acc_score = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t acc0 = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t acc1 = acc0;
    vint32m1_t acc2 = acc0;
    vint32m1_t acc3 = acc0;
    vint32m1_t acc4 = acc0;
    vint32m1_t acc5 = acc0;
    vint32m1_t acc6 = acc0;
    vint32m1_t acc7 = acc0;
    vint32m1_t acc8 = acc0;
    vint32m1_t acc9 = acc0;

    int i = 0;
    while (i < total) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(total - i));

        vint32m1_t vstage = __riscv_vle32_v_i32m1((const int32_t *)(stage + i), vl);

        size_t vl8 = __riscv_vsetvl_e8mf4(vl);
        vuint8mf4_t vmark8 = __riscv_vle8_v_u8mf4(marked + i, vl8);

        vl = __riscv_vsetvl_e32m1(vl8);
        vuint32m1_t vmark32 = __riscv_vzext_vf4_u32m1(vmark8, vl);
        vbool32_t mm = __riscv_vmsne_vx_u32m1_b32(vmark32, 0, vl);

        acc_score = __riscv_vadd_vx_i32m1_m(mm, acc_score, 1, vl);

        vbool32_t m0 = __riscv_vmseq_vx_i32m1_b32(vstage, 0, vl);
        vbool32_t m1 = __riscv_vmseq_vx_i32m1_b32(vstage, 1, vl);
        vbool32_t m2 = __riscv_vmseq_vx_i32m1_b32(vstage, 2, vl);
        vbool32_t m3 = __riscv_vmseq_vx_i32m1_b32(vstage, 3, vl);
        vbool32_t m4 = __riscv_vmseq_vx_i32m1_b32(vstage, 4, vl);
        vbool32_t m5 = __riscv_vmseq_vx_i32m1_b32(vstage, 5, vl);
        vbool32_t m6 = __riscv_vmseq_vx_i32m1_b32(vstage, 6, vl);
        vbool32_t m7 = __riscv_vmseq_vx_i32m1_b32(vstage, 7, vl);
        vbool32_t m8 = __riscv_vmseq_vx_i32m1_b32(vstage, 8, vl);
        vbool32_t m9 = __riscv_vmseq_vx_i32m1_b32(vstage, 9, vl);

        m0 = __riscv_vmand_mm_b32(m0, mm, vl);
        m1 = __riscv_vmand_mm_b32(m1, mm, vl);
        m2 = __riscv_vmand_mm_b32(m2, mm, vl);
        m3 = __riscv_vmand_mm_b32(m3, mm, vl);
        m4 = __riscv_vmand_mm_b32(m4, mm, vl);
        m5 = __riscv_vmand_mm_b32(m5, mm, vl);
        m6 = __riscv_vmand_mm_b32(m6, mm, vl);
        m7 = __riscv_vmand_mm_b32(m7, mm, vl);
        m8 = __riscv_vmand_mm_b32(m8, mm, vl);
        m9 = __riscv_vmand_mm_b32(m9, mm, vl);

        acc0 = __riscv_vadd_vx_i32m1_m(m0, acc0, 1, vl);
        acc1 = __riscv_vadd_vx_i32m1_m(m1, acc1, 1, vl);
        acc2 = __riscv_vadd_vx_i32m1_m(m2, acc2, 1, vl);
        acc3 = __riscv_vadd_vx_i32m1_m(m3, acc3, 1, vl);
        acc4 = __riscv_vadd_vx_i32m1_m(m4, acc4, 1, vl);
        acc5 = __riscv_vadd_vx_i32m1_m(m5, acc5, 1, vl);
        acc6 = __riscv_vadd_vx_i32m1_m(m6, acc6, 1, vl);
        acc7 = __riscv_vadd_vx_i32m1_m(m7, acc7, 1, vl);
        acc8 = __riscv_vadd_vx_i32m1_m(m8, acc8, 1, vl);
        acc9 = __riscv_vadd_vx_i32m1_m(m9, acc9, 1, vl);

        i += (int)vl;
    }

    vlmax = __riscv_vsetvl_e32m1(vlmax);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);

    vint32m1_t vscore = __riscv_vredsum_vs_i32m1_i32m1(acc_score, vzero, vlmax);
    int score = (int)__riscv_vmv_x_s_i32m1_i32(vscore);

    vint32m1_t v0 = __riscv_vredsum_vs_i32m1_i32m1(acc0, vzero, vlmax);
    vint32m1_t v1 = __riscv_vredsum_vs_i32m1_i32m1(acc1, vzero, vlmax);
    vint32m1_t v2 = __riscv_vredsum_vs_i32m1_i32m1(acc2, vzero, vlmax);
    vint32m1_t v3 = __riscv_vredsum_vs_i32m1_i32m1(acc3, vzero, vlmax);
    vint32m1_t v4 = __riscv_vredsum_vs_i32m1_i32m1(acc4, vzero, vlmax);
    vint32m1_t v5 = __riscv_vredsum_vs_i32m1_i32m1(acc5, vzero, vlmax);
    vint32m1_t v6 = __riscv_vredsum_vs_i32m1_i32m1(acc6, vzero, vlmax);
    vint32m1_t v7 = __riscv_vredsum_vs_i32m1_i32m1(acc7, vzero, vlmax);
    vint32m1_t v8 = __riscv_vredsum_vs_i32m1_i32m1(acc8, vzero, vlmax);
    vint32m1_t v9 = __riscv_vredsum_vs_i32m1_i32m1(acc9, vzero, vlmax);

    freq[0] = __riscv_vmv_x_s_i32m1_i32(v0);
    freq[1] = __riscv_vmv_x_s_i32m1_i32(v1);
    freq[2] = __riscv_vmv_x_s_i32m1_i32(v2);
    freq[3] = __riscv_vmv_x_s_i32m1_i32(v3);
    freq[4] = __riscv_vmv_x_s_i32m1_i32(v4);
    freq[5] = __riscv_vmv_x_s_i32m1_i32(v5);
    freq[6] = __riscv_vmv_x_s_i32m1_i32(v6);
    freq[7] = __riscv_vmv_x_s_i32m1_i32(v7);
    freq[8] = __riscv_vmv_x_s_i32m1_i32(v8);
    freq[9] = __riscv_vmv_x_s_i32m1_i32(v9);

    return score;
}
