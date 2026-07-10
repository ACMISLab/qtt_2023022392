/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6050
 * Dataset record id: teacher::codenet_418b72b45d99905e_simple_seed::whitelist_strict_v1
 * sample_id: codenet_418b72b45d99905e_simple_seed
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
int solve(const char str[], int n) {
    int balance = 0;
    int valid = 1;
    for (int i = 0; i < n; ++i) {
        char c = str[i];
        int is_open = (c == '(');
        int is_close = (c == ')');
        int can_close = (balance > 0);
        balance += is_open;
        valid = valid && (!is_close || can_close);
        balance -= (is_close && can_close);
    }
    return valid && (balance == 0);
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int solve(const char str[], int n)
{
    if (n <= 0) return 1;

    int balance = 0;
    size_t i = 0;
    size_t nn = (size_t)n;

    while (i < nn) {
        size_t vl = __riscv_vsetvl_e8m1(nn - i);

        vint8m1_t vc = __riscv_vle8_v_i8m1((const int8_t *)(str + i), vl);
        vbool8_t is_open = __riscv_vmseq_vx_i8m1_b8(vc, (int8_t)'(', vl);
        vbool8_t is_close = __riscv_vmseq_vx_i8m1_b8(vc, (int8_t)')', vl);

        vint8m1_t delta8 = __riscv_vmv_v_x_i8m1(0, vl);
        delta8 = __riscv_vmerge_vxm_i8m1(delta8, (int8_t)1, is_open, vl);
        delta8 = __riscv_vmerge_vxm_i8m1(delta8, (int8_t)-1, is_close, vl);

        vint16m2_t delta = __riscv_vsext_vf2_i16m2(delta8, vl);
        vint16m2_t prefix = delta;

        for (size_t offset = 1; offset < vl; offset <<= 1) {
            vint16m2_t shifted = __riscv_vslideup_vx_i16m2(__riscv_vmv_v_x_i16m2(0, vl), prefix, offset, vl);
            prefix = __riscv_vadd_vv_i16m2(prefix, shifted, vl);
        }

        vint16m1_t vmin = __riscv_vredmin_vs_i16m2_i16m1(prefix, __riscv_vmv_v_x_i16m1(32767, vl), vl);
        int min_prefix = (int)__riscv_vmv_x_s_i16m1_i16(vmin);
        if (balance + min_prefix < 0) return 0;

        vint16m1_t vsum = __riscv_vredsum_vs_i16m2_i16m1(delta, __riscv_vmv_v_x_i16m1(0, vl), vl);
        int sum = (int)__riscv_vmv_x_s_i16m1_i16(vsum);
        balance += sum;

        i += vl;
    }

    return (balance == 0);
}
