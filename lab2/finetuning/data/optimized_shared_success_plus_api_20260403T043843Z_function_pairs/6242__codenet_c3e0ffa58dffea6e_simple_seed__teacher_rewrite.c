/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6242
 * Dataset record id: teacher::codenet_c3e0ffa58dffea6e_simple_seed::whitelist_strict_v1
 * sample_id: codenet_c3e0ffa58dffea6e_simple_seed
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
int recur(const char *c, int *out, int n) {
    int i = 0;
    int total = 0;
    while (i < n) {
        int v = (c[i] == '(') + (c[i] == '[') - (c[i] == ')') - (c[i] == ']');
        out[i] = v;
        total += (v != 0);
        ++i;
    }
    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int recur(const char *c, int *out, int n)
{
    if (n <= 0) return 0;

    const size_t nn = (size_t)n;
    const size_t vlmax = __riscv_vsetvl_e8m1((size_t)-1);
    const vuint32m4_t vid = __riscv_vid_v_u32m4(vlmax);

    vuint32m4_t acc = __riscv_vmv_v_x_u32m4(0, vlmax);

    size_t i = 0;
    while (i < nn) {
        size_t rem = nn - i;
        if (rem >= vlmax) {
            vuint8m1_t vc = __riscv_vle8_v_u8m1((const uint8_t *)c + i, vlmax);

            vbool8_t m1 = __riscv_vmseq_vx_u8m1_b8(vc, (uint8_t)'(', vlmax);
            vbool8_t m2 = __riscv_vmseq_vx_u8m1_b8(vc, (uint8_t)'[', vlmax);
            vbool8_t m3 = __riscv_vmseq_vx_u8m1_b8(vc, (uint8_t)')', vlmax);
            vbool8_t m4 = __riscv_vmseq_vx_u8m1_b8(vc, (uint8_t)']', vlmax);
            vint8m1_t vzero8 = __riscv_vmv_v_x_i8m1(0, vlmax);
            vint8m1_t vone8 = __riscv_vmv_v_x_i8m1(1, vlmax);
            vint8m1_t p1 = __riscv_vmerge_vvm_i8m1(vzero8, vone8, m1, vlmax);
            vint8m1_t p2 = __riscv_vmerge_vvm_i8m1(vzero8, vone8, m2, vlmax);
            vint8m1_t q1 = __riscv_vmerge_vvm_i8m1(vzero8, vone8, m3, vlmax);
            vint8m1_t q2 = __riscv_vmerge_vvm_i8m1(vzero8, vone8, m4, vlmax);
            vint8m1_t pos = __riscv_vadd_vv_i8m1(p1, p2, vlmax);
            vint8m1_t neg = __riscv_vadd_vv_i8m1(q1, q2, vlmax);
            vint8m1_t v = __riscv_vsub_vv_i8m1(pos, neg, vlmax);

            vint16m2_t v16 = __riscv_vwadd_vx_i16m2(v, 0, vlmax);
            vint32m4_t v32 = __riscv_vwadd_vx_i32m4(v16, 0, vlmax);
            __riscv_vse32_v_i32m4((int32_t *)out + i, v32, vlmax);

            vbool8_t mnz = __riscv_vmsne_vx_i8m1_b8(v, 0, vlmax);
            acc = __riscv_vadd_vx_u32m4_m(mnz, acc, 1u, vlmax);

            i += vlmax;
        } else {
            vbool8_t in_range = __riscv_vmsltu_vx_u32m4_b8(vid, rem, vlmax);
            vuint8m1_t vc = __riscv_vle8_v_u8m1_m(in_range, (const uint8_t *)c + i, vlmax);

            vbool8_t m1 = __riscv_vmseq_vx_u8m1_b8(vc, (uint8_t)'(', vlmax);
            vbool8_t m2 = __riscv_vmseq_vx_u8m1_b8(vc, (uint8_t)'[', vlmax);
            vbool8_t m3 = __riscv_vmseq_vx_u8m1_b8(vc, (uint8_t)')', vlmax);
            vbool8_t m4 = __riscv_vmseq_vx_u8m1_b8(vc, (uint8_t)']', vlmax);
            vint8m1_t vzero8 = __riscv_vmv_v_x_i8m1(0, vlmax);
            vint8m1_t vone8 = __riscv_vmv_v_x_i8m1(1, vlmax);
            vint8m1_t p1 = __riscv_vmerge_vvm_i8m1(vzero8, vone8, m1, vlmax);
            vint8m1_t p2 = __riscv_vmerge_vvm_i8m1(vzero8, vone8, m2, vlmax);
            vint8m1_t q1 = __riscv_vmerge_vvm_i8m1(vzero8, vone8, m3, vlmax);
            vint8m1_t q2 = __riscv_vmerge_vvm_i8m1(vzero8, vone8, m4, vlmax);
            vint8m1_t pos = __riscv_vadd_vv_i8m1(p1, p2, vlmax);
            vint8m1_t neg = __riscv_vadd_vv_i8m1(q1, q2, vlmax);
            vint8m1_t v = __riscv_vsub_vv_i8m1(pos, neg, vlmax);

            vint16m2_t v16 = __riscv_vwadd_vx_i16m2(v, 0, vlmax);
            vint32m4_t v32 = __riscv_vwadd_vx_i32m4(v16, 0, vlmax);
            __riscv_vse32_v_i32m4_m(in_range, (int32_t *)out + i, v32, vlmax);

            vbool8_t mnz = __riscv_vmsne_vx_i8m1_b8(v, 0, vlmax);
            acc = __riscv_vadd_vx_u32m4_m(mnz, acc, 1u, vlmax);

            i = nn;
        }
    }

    vuint32m1_t vzero = __riscv_vmv_v_x_u32m1(0, 1);
    vuint32m1_t red = __riscv_vredsum_vs_u32m4_u32m1(acc, vzero, vlmax);
    return (int)__riscv_vmv_x_s_u32m1_u32(red);
}
