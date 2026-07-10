/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3830
 * Dataset record id: teacher::codenet_92ee8164cf0f7838_simple_seed::grounded_direct_v1
 * sample_id: codenet_92ee8164cf0f7838_simple_seed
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
int tdfb(const int *y, const int *m, const int *d, int *out, int n) {
    for (int i = 0; i < n; ++i) {
        int yi = y[i];
        int mi = m[i];
        int t = (yi - 1) * 195 + ((yi - 1) / 3) * 5;
        t += (mi - 1) * 58;
        t += (((yi % 3) != 0) && ((mi % 2) == 0)) ? ((mi - 1) * 2) : 0;
        out[i] = t + d[i];
    }
    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int tdfb(const int *y, const int *m, const int *d, int *out, int n)
{
    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vint32m1_t vy = __riscv_vle32_v_i32m1((const int32_t *)(y + i), vl);
        vint32m1_t vm = __riscv_vle32_v_i32m1((const int32_t *)(m + i), vl);
        vint32m1_t vd = __riscv_vle32_v_i32m1((const int32_t *)(d + i), vl);

        vint32m1_t y1 = __riscv_vadd_vx_i32m1(vy, -1, vl);
        vint32m1_t m1 = __riscv_vadd_vx_i32m1(vm, -1, vl);

        vint32m1_t t = __riscv_vmul_vx_i32m1(y1, 195, vl);
        vint32m1_t y1_div3 = __riscv_vdiv_vx_i32m1(y1, 3, vl);
        t = __riscv_vadd_vv_i32m1(t, __riscv_vmul_vx_i32m1(y1_div3, 5, vl), vl);

        t = __riscv_vadd_vv_i32m1(t, __riscv_vmul_vx_i32m1(m1, 58, vl), vl);

        vint32m1_t y_div3 = __riscv_vdiv_vx_i32m1(vy, 3, vl);
        vint32m1_t y_mod3 = __riscv_vsub_vv_i32m1(vy, __riscv_vmul_vx_i32m1(y_div3, 3, vl), vl);
        vbool32_t y_not_div3 = __riscv_vmsne_vx_i32m1_b32(y_mod3, 0, vl);

        vbool32_t m_even =
            __riscv_vmseq_vx_i32m1_b32(__riscv_vand_vx_i32m1(vm, 1, vl), 0, vl);

        vbool32_t cond = __riscv_vmand_mm_b32(y_not_div3, m_even, vl);
        vint32m1_t extra = __riscv_vmul_vx_i32m1(m1, 2, vl);
        t = __riscv_vadd_vv_i32m1_m(cond, t, extra, vl);

        t = __riscv_vadd_vv_i32m1(t, vd, vl);
        __riscv_vse32_v_i32m1((int32_t *)(out + i), t, vl);

        i += (int)vl;
    }
    return 0;
}
