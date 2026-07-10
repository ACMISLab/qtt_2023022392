/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2077
 * Dataset record id: teacher::codenet_4ad6d0eab11a1241_simple_seed::grounded_direct_v1
 * sample_id: codenet_4ad6d0eab11a1241_simple_seed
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
int max_f(const int *restrict num, int l) {
    int n = 0;
    for (int i = l; i > 0; --i) {
        n += num[i - 1];
        n *= 10;
    }
    return n / 10;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int max_f(const int *restrict num, int l)
{
    if (l <= 0) {
        return 0;
    }

    const size_t vl = __riscv_vsetvl_e32m1((size_t)-1);
    const vuint32m1_t vidx = __riscv_vid_v_u32m1(vl);

    uint32_t base_pow = 1u;
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl);

    for (int i = 0; i < l; i += (int)vl) {
        const size_t remain = (size_t)(l - i);
        const size_t cur = (remain < vl) ? remain : vl;
        const vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vidx, (uint32_t)cur, vl);

        uint32_t pow_buf[vl];
        uint32_t p = base_pow;
        for (size_t k = 0; k < cur; ++k) {
            pow_buf[k] = p;
            p *= 10u;
        }
        for (size_t k = cur; k < vl; ++k) {
            pow_buf[k] = 0u;
        }
        base_pow = p;

        const vint32m1_t vnum = __riscv_vle32_v_i32m1_m(m, (const int32_t *)(num + i), vl);
        const vint32m1_t vpow = __riscv_vle32_v_i32m1((const int32_t *)pow_buf, vl);
        const vint32m1_t vprod = __riscv_vmul_vv_i32m1(vnum, vpow, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, vprod, vl);
    }

    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
    const vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vl);
    return __riscv_vmv_x_s_i32m1_i32(vred);
}
