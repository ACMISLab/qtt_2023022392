/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6894
 * Dataset record id: teacher::codenet_7b11db0e32a978da_simple_seed::grounded_direct_v1
 * sample_id: codenet_7b11db0e32a978da_simple_seed
 * split: val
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
int check_bracket_stream_simple(const char *str, int n) {
    int idx = 0;
    int res = 1;
    while (idx < n) {
        char c = str[idx];
        int is_close = (c == ')') || (c == ']');
        res = res & (1 - is_close);
        idx++;
    }
    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int check_bracket_stream_simple(const char *str, int n)
{
    if (n <= 0) return 1;

    const size_t vlmax = __riscv_vsetvl_e8m1((size_t)-1);
    vuint8m1_t found = __riscv_vmv_v_x_u8m1(0, vlmax);

    int idx = 0;
    while (idx < n) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(n - idx));
        vuint8m1_t vx = __riscv_vle8_v_u8m1((const uint8_t *)(str + idx), vl);

        vbool8_t m1 = __riscv_vmseq_vx_u8m1_b8(vx, (uint8_t)')', vl);
        vbool8_t m2 = __riscv_vmseq_vx_u8m1_b8(vx, (uint8_t)']', vl);

        vuint8m1_t vzero = __riscv_vmv_v_x_u8m1(0, vl);
        vuint8m1_t t1 = __riscv_vmerge_vxm_u8m1(vzero, 1, m1, vl);
        vuint8m1_t t2 = __riscv_vmerge_vxm_u8m1(vzero, 1, m2, vl);
        vuint8m1_t t = __riscv_vor_vv_u8m1(t1, t2, vl);
        found = __riscv_vor_vv_u8m1(found, t, vl);

        idx += (int)vl;
    }

    vbool8_t any = __riscv_vmsne_vx_u8m1_b8(found, 0, vlmax);
    unsigned long cnt = __riscv_vcpop_m_b8(any, vlmax);
    return (cnt == 0) ? 1 : 0;
}
