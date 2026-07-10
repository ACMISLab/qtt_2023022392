/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2928
 * Dataset record id: teacher::codenet_6c045410181316e1_simple_seed::grounded_direct_v1
 * sample_id: codenet_6c045410181316e1_simple_seed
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
void simple_seed(const int *restrict a, int *restrict b, int n) {
    for (int i = 0; i < n; ++i) {
        b[i] = a[i];
    }
    for (int i = 0; i < n - 1; ++i) {
        int max_i = i;
        for (int j = i + 1; j < n; ++j) {
            max_i = (b[max_i] < b[j]) ? j : max_i;
        }
        if (max_i != i) {
            int tmp = b[i];
            b[i] = b[max_i];
            b[max_i] = tmp;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_seed(const int *restrict a, int *restrict b, int n)
{
    if (n <= 0) return;

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t va = __riscv_vle32_v_i32m1((const int32_t *)a + i, vl);
        __riscv_vse32_v_i32m1((int32_t *)b + i, va, vl);
        i += (int)vl;
    }

    for (int i = 0; i < n - 1; ++i) {
        size_t count = (size_t)(n - i);
        size_t vlmax = __riscv_vsetvl_e32m1(count);
        vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);

        vuint64m2_t vbest = __riscv_vmv_v_x_u64m2(0, vlmax);
        vuint64m2_t vzero = __riscv_vmv_v_x_u64m2(0, vlmax);

        for (size_t off = 0; off < count; off += vlmax) {
            size_t remaining = count - off;
            vbool32_t m_active = __riscv_vmsltu_vx_u32m1_b32(vid, remaining, vlmax);

            const int32_t *base = (const int32_t *)(b + i + (int)off);
            vint32m1_t v = __riscv_vle32_v_i32m1_m(m_active, base, vlmax);

            vuint32m1_t ord = __riscv_vreinterpret_v_i32m1_u32m1(v);
            ord = __riscv_vxor_vx_u32m1(ord, 0x80000000u, vlmax);

            vuint32m1_t idx = __riscv_vadd_vx_u32m1(vid, (uint32_t)(i + (int)off), vlmax);
            vuint32m1_t tie = __riscv_vnot_v_u32m1(idx, vlmax);

            vuint64m2_t ord64 = __riscv_vzext_vf2_u64m2(ord, vlmax);
            vuint64m2_t tie64 = __riscv_vzext_vf2_u64m2(tie, vlmax);
            vuint64m2_t key = __riscv_vor_vv_u64m2(__riscv_vsll_vx_u64m2(ord64, 32, vlmax), tie64, vlmax);

            vbool32_t m_inactive = __riscv_vmnot_m_b32(m_active, vlmax);
            key = __riscv_vmerge_vvm_u64m2(key, vzero, m_inactive, vlmax);
            vbest = __riscv_vmaxu_vv_u64m2(vbest, key, vlmax);
        }

        vuint64m1_t vinit = __riscv_vmv_v_x_u64m1(0, (size_t)1);
        vuint64m1_t vred = __riscv_vredmaxu_vs_u64m2_u64m1(vbest, vinit, vlmax);
        uint64_t best_key = 0;
        __riscv_vse64_v_u64m1(&best_key, vred, (size_t)1);

        int max_i = (int)(~(uint32_t)best_key);
        if (max_i != i) {
            int tmp = b[i];
            b[i] = b[max_i];
            b[max_i] = tmp;
        }
    }
}
