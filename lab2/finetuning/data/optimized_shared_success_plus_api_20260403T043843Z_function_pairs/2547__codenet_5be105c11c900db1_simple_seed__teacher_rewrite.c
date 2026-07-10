/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2547
 * Dataset record id: teacher::codenet_5be105c11c900db1_simple_seed::grounded_direct_v1
 * sample_id: codenet_5be105c11c900db1_simple_seed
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
int Eexist(int a, int b, const int *edge_b, const int *edge_e, int sz) {
    for (int i = 0; i < sz; ++i) {
        if ((edge_b[i] == a && edge_e[i] == b) ||
            (edge_b[i] == b && edge_e[i] == a)) {
            return i;
        }
    }
    return -1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int Eexist(int a, int b, const int *edge_b, const int *edge_e, int sz)
{
    for (int i = 0; i < sz; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(sz - i));

        vint32m1_t vbv = __riscv_vle32_v_i32m1((const int32_t *)(edge_b + i), vl);
        vint32m1_t vev = __riscv_vle32_v_i32m1((const int32_t *)(edge_e + i), vl);

        vbool32_t m_ab = __riscv_vmand_mm_b32(__riscv_vmseq_vx_i32m1_b32(vbv, (int32_t)a, vl),
                                              __riscv_vmseq_vx_i32m1_b32(vev, (int32_t)b, vl),
                                              vl);
        vbool32_t m_ba = __riscv_vmand_mm_b32(__riscv_vmseq_vx_i32m1_b32(vbv, (int32_t)b, vl),
                                              __riscv_vmseq_vx_i32m1_b32(vev, (int32_t)a, vl),
                                              vl);
        vbool32_t m = __riscv_vmor_mm_b32(m_ab, m_ba, vl);

        long first = __riscv_vfirst_m_b32(m, vl);
        if (first >= 0) {
            return i + (int)first;
        }

        i += (int)vl;
    }

    return -1;
}
