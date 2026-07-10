/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0882
 * Dataset record id: teacher::codenet_17837352e8e31e0f_simple_seed::grounded_direct_v1
 * sample_id: codenet_17837352e8e31e0f_simple_seed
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
void simple_seed(int n, int *restrict vec) {
    for (int i = n - 1; i >= 1; --i) {
        int row_i = i * 5;
        for (int j = 0; j < 5; ++j) {
            int dst = row_i + j;
            int found = -1;
            if (vec[dst] == -1) {
                for (int k = i - 1; k >= 0; --k) {
                    int src = k * 5 + j;
                    int take = (found < 0) && (vec[src] > 0);
                    found = take ? src : found;
                }
                if (found >= 0) {
                    vec[dst] = vec[found];
                    vec[found] = -1;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_seed(int n, int *restrict vec)
{
    const size_t vl = __riscv_vsetvl_e32m1(5);

    for (int i = n - 1; i >= 1; --i) {
        int *dst_ptr = vec + i * 5;
        vint32m1_t vdst = __riscv_vle32_v_i32m1((const int32_t *)dst_ptr, vl);

        vbool32_t pending = __riscv_vmseq_vx_i32m1_b32(vdst, -1, vl);
        if (__riscv_vcpop_m_b32(pending, vl) == 0) {
            continue;
        }

        for (int k = i - 1; k >= 0; --k) {
            int *src_ptr = vec + k * 5;
            vint32m1_t vsrc = __riscv_vle32_v_i32m1((const int32_t *)src_ptr, vl);

            vbool32_t m_pos = __riscv_vmsgt_vx_i32m1_b32(vsrc, 0, vl);
            vbool32_t take = __riscv_vmand_mm_b32(pending, m_pos, vl);
            if (__riscv_vcpop_m_b32(take, vl) != 0) {
                vdst = __riscv_vmerge_vvm_i32m1(vdst, vsrc, take, vl);
                vsrc = __riscv_vmerge_vxm_i32m1(vsrc, -1, take, vl);
                __riscv_vse32_v_i32m1((int32_t *)src_ptr, vsrc, vl);

                pending = __riscv_vmandn_mm_b32(pending, take, vl);
                if (__riscv_vcpop_m_b32(pending, vl) == 0) {
                    break;
                }
            }
        }

        __riscv_vse32_v_i32m1((int32_t *)dst_ptr, vdst, vl);
    }
}
