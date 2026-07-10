/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5291
 * Dataset record id: teacher::codenet_d250f7977bcb4d3d_simple_seed::grounded_direct_v1
 * sample_id: codenet_d250f7977bcb4d3d_simple_seed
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
int Eexist(const int *u, const int *v, int sz, int a, int b) {
    for (int i = 0; i < sz; i++) {
        if ((u[i] == a && v[i] == b) || (u[i] == b && v[i] == a)) return i;
    }
    return -1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int Eexist(const int *u, const int *v, int sz, int a, int b)
{
    if (sz <= 0) {
        return -1;
    }

    for (int i = 0; i < sz;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(sz - i));
        vint32m1_t vu = __riscv_vle32_v_i32m1((const int32_t *)(u + i), vl);
        vint32m1_t vv = __riscv_vle32_v_i32m1((const int32_t *)(v + i), vl);

        vbool32_t mu_a = __riscv_vmseq_vx_i32m1_b32(vu, a, vl);
        vbool32_t mv_b = __riscv_vmseq_vx_i32m1_b32(vv, b, vl);
        vbool32_t m1 = __riscv_vmand_mm_b32(mu_a, mv_b, vl);

        vbool32_t mu_b = __riscv_vmseq_vx_i32m1_b32(vu, b, vl);
        vbool32_t mv_a = __riscv_vmseq_vx_i32m1_b32(vv, a, vl);
        vbool32_t m2 = __riscv_vmand_mm_b32(mu_b, mv_a, vl);

        vbool32_t m = __riscv_vmor_mm_b32(m1, m2, vl);
        ptrdiff_t first = __riscv_vfirst_m_b32(m, vl);
        if (first >= 0) {
            return i + (int)first;
        }

        i += (int)vl;
    }

    return -1;
}
