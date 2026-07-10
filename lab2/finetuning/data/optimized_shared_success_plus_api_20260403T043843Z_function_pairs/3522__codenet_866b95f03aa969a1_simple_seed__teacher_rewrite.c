/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3522
 * Dataset record id: teacher::codenet_866b95f03aa969a1_simple_seed::grounded_direct_v1
 * sample_id: codenet_866b95f03aa969a1_simple_seed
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
void simple_seed_copy_sort_desc(const int *restrict a, int *restrict b, int n) {
    int i, j, max_i, tmp;

    for (i = 0; i < n; ++i) {
        b[i] = a[i];
    }

    for (i = 0; i < n - 1; ++i) {
        max_i = i;
        for (j = i + 1; j < n; ++j) {
            max_i = (b[max_i] < b[j]) ? j : max_i;
        }
        if (max_i != i) {
            tmp = b[i];
            b[i] = b[max_i];
            b[max_i] = tmp;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_seed_copy_sort_desc(const int *restrict a, int *restrict b, int n)
{
    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t va = __riscv_vle32_v_i32m1((const int32_t *)(a + i), vl);
        __riscv_vse32_v_i32m1((int32_t *)(b + i), va, vl);
        i += (int)vl;
    }

    for (int i = 0; i < n - 1; ++i) {
        int max_i = i;
        size_t remaining = (size_t)(n - i);
        size_t vlmax = __riscv_vsetvl_e32m1(remaining);
        vuint64m2_t vkey_acc = __riscv_vmv_v_x_u64m2(0, vlmax);

        size_t processed = 0;
        while (processed + vlmax <= remaining) {
            int base = i + (int)processed;
            vuint32m1_t vraw = __riscv_vle32_v_u32m1((const uint32_t *)(b + base), vlmax);
            vuint32m1_t vbiased = __riscv_vxor_vx_u32m1(vraw, 0x80000000u, vlmax);

            vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
            vuint32m1_t vidx = __riscv_vadd_vx_u32m1(vid, (uint32_t)base, vlmax);
            vuint32m1_t vidx_inv = __riscv_vxor_vx_u32m1(vidx, 0xFFFFFFFFu, vlmax);

            vuint64m2_t vhi = __riscv_vzext_vf2_u64m2(vbiased, vlmax);
            vhi = __riscv_vsll_vx_u64m2(vhi, 32, vlmax);
            vuint64m2_t vlo = __riscv_vzext_vf2_u64m2(vidx_inv, vlmax);
            vuint64m2_t vkey = __riscv_vor_vv_u64m2(vhi, vlo, vlmax);

            vkey_acc = __riscv_vmaxu_vv_u64m2(vkey_acc, vkey, vlmax);
            processed += vlmax;
        }

        uint64_t tail_key = 0;
        for (size_t t = processed; t < remaining; ++t) {
            uint32_t biased = ((uint32_t)b[i + (int)t]) ^ 0x80000000u;
            uint32_t idx = (uint32_t)(i + (int)t);
            uint64_t key = (((uint64_t)biased) << 32) | (uint64_t)(~idx);
            if (key > tail_key) {
                tail_key = key;
            }
        }

        vuint64m1_t vzero = __riscv_vmv_v_x_u64m1(0, vlmax);
        vuint64m1_t vred = __riscv_vredmaxu_vs_u64m2_u64m1(vkey_acc, vzero, vlmax);
        uint64_t vec_key = __riscv_vmv_x_s_u64m1_u64(vred);
        uint64_t max_key = vec_key > tail_key ? vec_key : tail_key;
        max_i = (int)(~(uint32_t)max_key);
        if (max_i != i) {
            int tmp = b[i];
            b[i] = b[max_i];
            b[max_i] = tmp;
        }
    }
}
