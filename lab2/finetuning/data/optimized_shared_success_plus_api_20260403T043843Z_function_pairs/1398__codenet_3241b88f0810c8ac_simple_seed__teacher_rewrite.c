/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1398
 * Dataset record id: teacher::codenet_3241b88f0810c8ac_simple_seed::grounded_direct_v1
 * sample_id: codenet_3241b88f0810c8ac_simple_seed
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
int calc_days_simple(int Y, int M, const int *month_days) {
    int days = 0;
    for (int i = 1; i < M; ++i) {
        int add = (Y % 3 == 0) ? month_days[0] : month_days[i - 1];
        days += add;
    }
    return days;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int calc_days_simple(int Y, int M, const int *month_days)
{
    int n = M - 1;
    if (n <= 0) {
        return 0;
    }

    const size_t count = (size_t)n;
    const size_t vlmax = __riscv_vsetvl_e32m1(count);
    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vsum = vzero;
    size_t i = 0;

    if ((Y % 3) == 0) {
        const int32_t v = (int32_t)month_days[0];
        const vint32m1_t vfull = __riscv_vmv_v_x_i32m1(v, vlmax);

        while (i + vlmax <= count) {
            vsum = __riscv_vadd_vv_i32m1(vsum, vfull, vlmax);
            i += vlmax;
        }
        if (i < count) {
            const size_t rem = count - i;
            const vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
            const vbool32_t mask = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)rem, vlmax);
            const vint32m1_t vtail = __riscv_vmerge_vxm_i32m1(vzero, v, mask, vlmax);
            vsum = __riscv_vadd_vv_i32m1(vsum, vtail, vlmax);
        }
    } else {
        const int32_t *base = (const int32_t *)(const void *)month_days;

        while (i + vlmax <= count) {
            const vint32m1_t vec = __riscv_vle32_v_i32m1(base + i, vlmax);
            vsum = __riscv_vadd_vv_i32m1(vsum, vec, vlmax);
            i += vlmax;
        }
        if (i < count) {
            const size_t rem = count - i;
            const vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
            const vbool32_t mask = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)rem, vlmax);
            vint32m1_t vec = __riscv_vle32_v_i32m1_m(mask, base + i, vlmax);
            vec = __riscv_vmerge_vxm_i32m1(vec, 0, __riscv_vmnot_m_b32(mask, vlmax), vlmax);
            vsum = __riscv_vadd_vv_i32m1(vsum, vec, vlmax);
        }
    }

    const vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vlmax);
    return (int)__riscv_vmv_x_s_i32m1_i32(red);
}
