/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5371
 * Dataset record id: teacher::codenet_d5a9174e02f967e3_simple_seed::grounded_direct_v1
 * sample_id: codenet_d5a9174e02f967e3_simple_seed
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
int to_int(const char *s, const int *f) {
    int n = 0;
    for (int i = 0; s[i] != '\0'; ++i) {
        if (f[(unsigned char)s[i]] != 0) {
            n += f[(unsigned char)s[i]];
        } else {
            n += (s[i] - '0') * f[(unsigned char)s[i + 1]];
            ++i;
        }
    }
    return n;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int to_int(const char *s, const int *f)
{
    int len = 0;
    while (s[len] != '\0') {
        ++len;
    }
    if (len <= 0) {
        return 0;
    }

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);
    int prev_digit = 0;

    int pos = 0;
    while (pos < len) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(len - pos));
        const size_t vl8 = __riscv_vsetvl_e8mf4(vl);

        const vuint8mf4_t vch = __riscv_vle8_v_u8mf4((const uint8_t *)(s + pos), vl8);
        const vuint8mf4_t vch_next = __riscv_vle8_v_u8mf4((const uint8_t *)(s + pos + 1), vl8);

        vl = __riscv_vsetvl_e32m1(vl8);
        const vuint32m1_t vidx = __riscv_vzext_vf4_u32m1(vch, vl);
        const vuint32m1_t vidx_bytes = __riscv_vsll_vx_u32m1(vidx, 2, vl);
        const vint32m1_t vfcur = __riscv_vluxei32_v_i32m1((const int32_t *)f, vidx_bytes, vl);

        const vuint32m1_t vidx2 = __riscv_vzext_vf4_u32m1(vch_next, vl);
        const vuint32m1_t vidx2_bytes = __riscv_vsll_vx_u32m1(vidx2, 2, vl);
        const vint32m1_t vfnext = __riscv_vluxei32_v_i32m1((const int32_t *)f, vidx2_bytes, vl);

        const vbool32_t mdigit = __riscv_vmseq_vx_i32m1_b32(vfcur, 0, vl);
        const vint32m1_t vzero32 = __riscv_vmv_v_x_i32m1(0, vl);
        const vint32m1_t vdigflag = __riscv_vmerge_vxm_i32m1(vzero32, 1, mdigit, vl);
        const vint32m1_t vmultflag = __riscv_vslide1up_vx_i32m1(vdigflag, prev_digit, vl);
        const vbool32_t mmult = __riscv_vmsne_vx_i32m1_b32(vmultflag, 0, vl);

        const vuint8mf4_t vdig8 = __riscv_vsub_vx_u8mf4(vch, (uint8_t)'0', vl8);
        const vuint32m1_t vdig_u32 = __riscv_vzext_vf4_u32m1(vdig8, vl);
        const vint32m1_t vdig = __riscv_vreinterpret_v_u32m1_i32m1(vdig_u32);
        const vint32m1_t vprod = __riscv_vmul_vv_i32m1(vdig, vfnext, vl);

        vint32m1_t vcontrib = vfcur;
        vcontrib = __riscv_vmerge_vvm_i32m1(vcontrib, vprod, mdigit, vl);
        vcontrib = __riscv_vmerge_vvm_i32m1(vcontrib, vzero32, mmult, vl);

        const vint64m2_t vcontrib64 = __riscv_vsext_vf2_i64m2(vcontrib, vl);
        vacc = __riscv_vadd_vv_i64m2(vacc, vcontrib64, vl);

        const unsigned char last = (unsigned char)s[pos + (int)vl - 1];
        prev_digit = (f[last] == 0);
        pos += (int)vl;
    }

    const vint64m1_t vzero64 = __riscv_vmv_v_x_i64m1(0, 1);
    const vint64m1_t vsum = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero64, vlmax);
    int64_t result = 0;
    __riscv_vse64_v_i64m1(&result, vsum, 1);
    return (int)result;
}
