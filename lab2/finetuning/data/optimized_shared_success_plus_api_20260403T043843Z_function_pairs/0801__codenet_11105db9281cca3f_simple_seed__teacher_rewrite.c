/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0801
 * Dataset record id: teacher::codenet_11105db9281cca3f_simple_seed::grounded_direct_v1
 * sample_id: codenet_11105db9281cca3f_simple_seed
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
int fenwick_prefix_sum(const int *BIT, int index) {
    int ret = 0;
    index += 1;
    while (index > 0) {
        ret += BIT[index];
        index -= (index & (-index));
    }
    return ret;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int fenwick_prefix_sum(const int *BIT, int index)
{
    int32_t vals[64];
    int k = 0;

    index += 1;
    while (index > 0) {
        vals[k++] = (int32_t)BIT[index];
        index -= (index & (-index));
    }

    if (k <= 0) {
        return 0;
    }

    const size_t vlmax = __riscv_vsetvl_e32m4((size_t)k);
    const vuint32m4_t vid = __riscv_vid_v_u32m4(vlmax);
    vint32m4_t vacc = __riscv_vmv_v_x_i32m4(0, vlmax);

    for (int i = 0; i < k; i += (int)vlmax) {
        int rem = k - i;
        vbool8_t m_act = __riscv_vmsltu_vx_u32m4_b8(vid, (uint32_t)rem, vlmax);
        vint32m4_t v = __riscv_vle32_v_i32m4_m(m_act, (const int32_t *)(vals + i), vlmax);
        v = __riscv_vmerge_vxm_i32m4(v, 0, __riscv_vmnot_m_b8(m_act, vlmax), vlmax);
        vacc = __riscv_vadd_vv_i32m4(vacc, v, vlmax);
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, 1);
    vint32m1_t vred = __riscv_vredsum_vs_i32m4_i32m1(vacc, vzero, vlmax);
    int32_t out = 0;
    __riscv_vse32_v_i32m1(&out, vred, 1);
    return (int)out;
}
