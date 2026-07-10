/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3147
 * Dataset record id: teacher::codenet_77739057f32cf54f_simple_seed::grounded_direct_v1
 * sample_id: codenet_77739057f32cf54f_simple_seed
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
void simple_seed(const int *restrict month, const int *restrict day, int *restrict out, int n) {
    for (int i = 0; i < n; ++i) {
        int m = month[i];
        int d = day[i];
        int cnt = 10 - m;
        cnt = (cnt > 0) ? cnt : 0;
        int odd_count = (cnt >> 1) + ((cnt & 1) & ((m + 1) & 1));
        int sum = ((m & 1) ? 20 : 19) - d + 1;
        out[i] = sum + cnt * 19 + odd_count;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_seed(const int *restrict month, const int *restrict day, int *restrict out, int n)
{
    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vint32m1_t vm = __riscv_vle32_v_i32m1((const int32_t *)(month + i), vl);
        vint32m1_t vd = __riscv_vle32_v_i32m1((const int32_t *)(day + i), vl);

        vint32m1_t cnt = __riscv_vrsub_vx_i32m1(vm, 10, vl);
        vbool32_t cnt_neg = __riscv_vmslt_vx_i32m1_b32(cnt, 0, vl);
        cnt = __riscv_vmerge_vxm_i32m1(cnt, 0, cnt_neg, vl);

        vint32m1_t half = __riscv_vsra_vx_i32m1(cnt, 1, vl);
        vint32m1_t cnt_lsb = __riscv_vand_vx_i32m1(cnt, 1, vl);
        vint32m1_t mp1 = __riscv_vadd_vx_i32m1(vm, 1, vl);
        vint32m1_t mp1_lsb = __riscv_vand_vx_i32m1(mp1, 1, vl);
        vint32m1_t add1 = __riscv_vand_vv_i32m1(cnt_lsb, mp1_lsb, vl);
        vint32m1_t odd_count = __riscv_vadd_vv_i32m1(half, add1, vl);

        vint32m1_t base20 = __riscv_vrsub_vx_i32m1(vd, 20, vl);
        vint32m1_t m_lsb = __riscv_vand_vx_i32m1(vm, 1, vl);
        vint32m1_t sum = __riscv_vadd_vv_i32m1(base20, m_lsb, vl);

        vint32m1_t prod = __riscv_vmul_vx_i32m1(cnt, 19, vl);
        vint32m1_t outv = __riscv_vadd_vv_i32m1(sum, prod, vl);
        outv = __riscv_vadd_vv_i32m1(outv, odd_count, vl);

        __riscv_vse32_v_i32m1((int32_t *)(out + i), outv, vl);
        i += (int)vl;
    }
}
