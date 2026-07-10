/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2594
 * Dataset record id: teacher::codenet_5e55820ea3589302_simple_seed::grounded_direct_v1
 * sample_id: codenet_5e55820ea3589302_simple_seed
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
int is_balanced(const char *s, int l, int r) {
    int cnt = 1;
    for (int i = l + 1; i < r; ++i) {
        char c = s[i];
        cnt += (c == '(') + (c == '[');
        cnt -= (c == ')') + (c == ']');
    }
    return cnt == 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int is_balanced(const char *s, int l, int r)
{
    int cnt = 1;
    int i = l + 1;
    if (i >= r) {
        return 0;
    }

    const uint8_t *p = (const uint8_t *)(s + i);
    size_t n = (size_t)(r - i);

    size_t vlmax = __riscv_vsetvl_e8m1((size_t)-1);
    vint32m4_t acc = __riscv_vmv_v_x_i32m4(0, vlmax);

    while (n > 0) {
        size_t vl = __riscv_vsetvl_e8m1(n);

        vuint8m1_t bytes = __riscv_vle8_v_u8m1(p, vl);
        vint8m1_t z8 = __riscv_vmv_v_x_i8m1(0, vl);
        vint8m1_t delta = z8;

        vbool8_t m;
        vint8m1_t inc;

        m = __riscv_vmseq_vx_u8m1_b8(bytes, (uint8_t)'(', vl);
        inc = __riscv_vmerge_vxm_i8m1(z8, 1, m, vl);
        delta = __riscv_vadd_vv_i8m1(delta, inc, vl);

        m = __riscv_vmseq_vx_u8m1_b8(bytes, (uint8_t)'[', vl);
        inc = __riscv_vmerge_vxm_i8m1(z8, 1, m, vl);
        delta = __riscv_vadd_vv_i8m1(delta, inc, vl);

        m = __riscv_vmseq_vx_u8m1_b8(bytes, (uint8_t)')', vl);
        inc = __riscv_vmerge_vxm_i8m1(z8, -1, m, vl);
        delta = __riscv_vadd_vv_i8m1(delta, inc, vl);

        m = __riscv_vmseq_vx_u8m1_b8(bytes, (uint8_t)']', vl);
        inc = __riscv_vmerge_vxm_i8m1(z8, -1, m, vl);
        delta = __riscv_vadd_vv_i8m1(delta, inc, vl);

        vint32m4_t delta32 = __riscv_vsext_vf4_i32m4(delta, vl);
        acc = __riscv_vadd_vv_i32m4(acc, delta32, vl);

        p += vl;
        n -= vl;
    }

    vint32m1_t red = __riscv_vredsum_vs_i32m4_i32m1(acc, __riscv_vmv_v_x_i32m1(0, vlmax), vlmax);
    cnt += __riscv_vmv_x_s_i32m1_i32(red);
    return cnt == 0;
}
