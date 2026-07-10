/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2660
 * Dataset record id: teacher::codenet_61c1c6a51514e87c_simple_seed::grounded_direct_v1
 * sample_id: codenet_61c1c6a51514e87c_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
 * profile_bucket: mat2d_int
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
int flip_sparse_columns_if_ready(int *mp, int r, int c, int x)
{
    int flipped = 0;
    if (x + 1 != r)
        return 0;
    for (int j = 0; j < c; ++j)
    {
        int ones = 0;
        for (int i = 0; i < r; ++i)
            ones += mp[i * c + j] != 0;
        if (ones * 2 < r)
        {
            ++flipped;
            for (int i = 0; i < r; ++i)
            {
                int idx = i * c + j;
                mp[idx] = 1 - (mp[idx] != 0);
            }
        }
    }
    return flipped;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int flip_sparse_columns_if_ready(int *mp, int r, int c, int x)
{
    int flipped = 0;
    if (x + 1 != r)
        return 0;

    if (r <= 0 || c <= 0)
        return 0;

    const int thr = (r - 1) >> 1;

    for (int j0 = 0; j0 < c; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(c - j0));
        vint32m1_t vcount = __riscv_vmv_v_x_i32m1(0, vl);

        for (int i = 0; i < r; ++i) {
            const int32_t *rowp =
                (const int32_t *)(mp + (size_t)i * (size_t)c + (size_t)j0);
            vint32m1_t vrow = __riscv_vle32_v_i32m1(rowp, vl);
            vbool32_t m_nz = __riscv_vmsne_vx_i32m1_b32(vrow, 0, vl);
            vcount = __riscv_vadd_vx_i32m1_m(m_nz, vcount, 1, vl);
        }

        vbool32_t m_flip = __riscv_vmsle_vx_i32m1_b32(vcount, thr, vl);
        size_t n_flip = __riscv_vcpop_m_b32(m_flip, vl);
        flipped += (int)n_flip;

        if (n_flip) {
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            for (int i = 0; i < r; ++i) {
                int32_t *rowp = (int32_t *)(mp + (size_t)i * (size_t)c + (size_t)j0);
                vint32m1_t vrow = __riscv_vle32_v_i32m1(rowp, vl);
                vbool32_t m_zero = __riscv_vmseq_vx_i32m1_b32(vrow, 0, vl);
                vint32m1_t vflipval = __riscv_vmerge_vxm_i32m1(vzero, 1, m_zero, vl);
                vint32m1_t vout = __riscv_vmerge_vvm_i32m1(vrow, vflipval, m_flip, vl);
                __riscv_vse32_v_i32m1(rowp, vout, vl);
            }
        }

        j0 += (int)vl;
    }

    return flipped;
}
