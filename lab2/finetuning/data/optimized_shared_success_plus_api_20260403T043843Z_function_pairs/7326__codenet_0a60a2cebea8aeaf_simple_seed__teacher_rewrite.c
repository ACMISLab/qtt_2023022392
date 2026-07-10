/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7326
 * Dataset record id: teacher::codenet_0a60a2cebea8aeaf_simple_seed::whitelist_strict_v1
 * sample_id: codenet_0a60a2cebea8aeaf_simple_seed
 * split: test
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
int is_square_num(const int *arr, int len, int n) {
    int hit = 0;
    for (int i = 0; i < len; ++i) {
        int v = *(arr + i);
        hit += (v * v == n);
    }
    return hit > 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int is_square_num(const int *arr, int len, int n)
{
    if (len <= 0) {
        return 0;
    }

    size_t vl = __riscv_vsetvlmax_e32m1();
    vuint32m1_t vid = __riscv_vid_v_u32m1(vl);

    vint32m1_t vcnt = __riscv_vmv_v_x_i32m1(0, vl);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
    vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);

    for (int i = 0; i < len; i += (int)vl) {
        uint32_t rem = (uint32_t)(len - i);
        vbool32_t m_active = __riscv_vmsltu_vx_u32m1_b32(vid, rem, vl);

        vint32m1_t va = __riscv_vle32_v_i32m1_m(m_active, (const int32_t *)(arr + i), vl);
        vint32m1_t vsq = __riscv_vmul_vv_i32m1(va, va, vl);

        vbool32_t m_eq = __riscv_vmseq_vx_i32m1_b32(vsq, (int32_t)n, vl);
        m_eq = __riscv_vmand_mm_b32(m_eq, m_active, vl);

        vint32m1_t vadd = __riscv_vmerge_vvm_i32m1(vzero, vone, m_eq, vl);
        vcnt = __riscv_vadd_vv_i32m1(vcnt, vadd, vl);
    }

    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vcnt, vzero, vl);
    int hit = (int)__riscv_vmv_x_s_i32m1_i32(vred);
    return hit > 0;
}
