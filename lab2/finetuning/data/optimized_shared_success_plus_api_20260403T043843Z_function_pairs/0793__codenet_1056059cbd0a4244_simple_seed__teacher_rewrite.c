/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0793
 * Dataset record id: teacher::codenet_1056059cbd0a4244_simple_seed::grounded_direct_v1
 * sample_id: codenet_1056059cbd0a4244_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
int sum_split_chars(const char *restrict s, int n, int i) {
    int temp = 0;
    for (int j = n - 1; j > i; --j) {
        temp += s[j];
    }
    for (int j = 0; j <= i; ++j) {
        temp += s[j];
    }
    return temp;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int sum_split_chars(const char *restrict s, int n, int i)
{
    (void)i;
    if (n <= 0) return 0;

    size_t vlmax = __riscv_vsetvl_e8m1((size_t)n);
    vuint32m4_t vid = __riscv_vid_v_u32m4(vlmax);
    vint32m4_t vacc = __riscv_vmv_v_x_i32m4(0, vlmax);

    for (int idx = 0; idx < n; idx += (int)vlmax) {
        int rem = n - idx;
        vbool8_t m_act = __riscv_vmsltu_vx_u32m4_b8(vid, (uint32_t)rem, vlmax);
        vint8m1_t vb = __riscv_vle8_v_i8m1_m(m_act, (const int8_t *)(s + idx), vlmax);
        vb = __riscv_vmerge_vxm_i8m1(vb, 0, __riscv_vmnot_m_b8(m_act, vlmax), vlmax);

        vint32m4_t vw = __riscv_vsext_vf4_i32m4(vb, vlmax);
        vacc = __riscv_vadd_vv_i32m4(vacc, vw, vlmax);
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, 1);
    vint32m1_t vred = __riscv_vredsum_vs_i32m4_i32m1(vacc, vzero, vlmax);
    int32_t out;
    __riscv_vse32_v_i32m1(&out, vred, 1);
    return (int)out;
}
