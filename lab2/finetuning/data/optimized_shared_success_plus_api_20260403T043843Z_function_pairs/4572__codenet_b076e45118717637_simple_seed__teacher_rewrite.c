/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4572
 * Dataset record id: teacher::codenet_b076e45118717637_simple_seed::grounded_direct_v1
 * sample_id: codenet_b076e45118717637_simple_seed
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
int simple_seed_build_max(int *restrict nums, int m, int insmaxrank) {
    int max = 0;
    for (int i = 0; i < m; ++i) {
        int insmax = 0;
        int index = 0;
        for (int j = 0; j < m; ++j) {
            int v = nums[j];
            int better = v > insmax;
            insmax = better ? v : insmax;
            index = better ? j : index;
        }
        nums[index] = 0;
        max += insmax * insmaxrank;
        insmaxrank /= 10;
    }
    int num = max;
    for (int i = 0; i < m; ++i) {
        nums[m - 1 - i] = num % 10;
        num /= 10;
    }
    return max;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed_build_max(int *restrict nums, int m, int insmaxrank)
{
    int max = 0;

    for (int i = 0; i < m; ++i) {
        int insmax = 0;
        int index = 0;

        if (m > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)m);
            int chunk = (int)vl;

            vint32m1_t best_val = __riscv_vmv_v_x_i32m1(0, vl);
            vuint32m1_t best_idx = __riscv_vmv_v_x_u32m1(0, vl);
            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);

            int j = 0;
            for (; j + chunk <= m; j += chunk) {
                vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(nums + j), vl);

                vbool32_t m_better = __riscv_vmsgt_vv_i32m1_b32(v, best_val, vl);
                best_val = __riscv_vmerge_vvm_i32m1(best_val, v, m_better, vl);

                vuint32m1_t idx = __riscv_vadd_vx_u32m1(vid, (unsigned int)j, vl);
                best_idx = __riscv_vmerge_vvm_u32m1(best_idx, idx, m_better, vl);
            }

            vint32m1_t vzero_i32 = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t vred_max = __riscv_vredmax_vs_i32m1_i32m1(best_val, vzero_i32, vl);
            int tmp_max[1];
            size_t vl1 = __riscv_vsetvl_e32m1(1);
            __riscv_vse32_v_i32m1(tmp_max, vred_max, vl1);
            insmax = tmp_max[0];

            vbool32_t m_eq = __riscv_vmseq_vx_i32m1_b32(best_val, insmax, vl);
            vuint32m1_t vsentinel = __riscv_vmv_v_x_u32m1(0xFFFFFFFFu, vl);
            vuint32m1_t idx_sel = __riscv_vmerge_vvm_u32m1(vsentinel, best_idx, m_eq, vl);
            vuint32m1_t vred_idx = __riscv_vredminu_vs_u32m1_u32m1(idx_sel, vsentinel, vl);
            unsigned int tmp_idx[1];
            __riscv_vse32_v_u32m1(tmp_idx, vred_idx, vl1);
            index = (int)tmp_idx[0];

            for (int t = j; t < m; ++t) {
                int v = nums[t];
                if (v > insmax) {
                    insmax = v;
                    index = t;
                }
            }
        }

        nums[index] = 0;
        max += insmax * insmaxrank;
        insmaxrank /= 10;
    }

    int num = max;
    for (int i = 0; i < m; ++i) {
        nums[m - 1 - i] = num % 10;
        num /= 10;
    }

    return max;
}
