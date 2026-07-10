/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1108
 * Dataset record id: teacher::codenet_2747f29c3a80a05d_variant_b::grounded_direct_v1
 * sample_id: codenet_2747f29c3a80a05d_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
int count_mixed_2x2_blocks_sum(const int *mat, int rows, int cols, int target) {
    int count = 0;
    if (mat == 0 || rows < 2 || cols < 2) {
        return 0;
    }

    for (int r = 0; r < rows - 1; ++r) {
        for (int c = 0; c < cols - 1; ++c) {
            int base = r * cols + c;
            int a = mat[base];
            int b = mat[base + 1];
            int c0 = mat[base + cols];
            int d = mat[base + cols + 1];

            if (!((a == b) && (a == c0) && (a == d))) {
                if ((a + b + c0 + d) == target) {
                    count++;
                }
            }
        }
    }

    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_mixed_2x2_blocks_sum(const int *mat, int rows, int cols, int target)
{
    if (mat == 0 || rows < 2 || cols < 2) {
        return 0;
    }

    const int limit = cols - 1;
    const size_t vlmax = __riscv_vsetvlmax_e32m1();
    const vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
    const vbool32_t m_all = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)vlmax, vlmax);
    vuint32m1_t vcount = __riscv_vmv_v_x_u32m1(0, vlmax);

    for (int r = 0; r < rows - 1; ++r) {
        const int *row0 = mat + r * cols;
        const int *row1 = row0 + cols;
        int c = 0;

        while (c < limit) {
            const size_t remaining = (size_t)(limit - c);
            const vbool32_t active =
                (remaining >= vlmax)
                    ? m_all
                    : __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)remaining, vlmax);

            const int *p0 = row0 + c;
            const int *p1 = row1 + c;

            const vint32m1_t va = __riscv_vle32_v_i32m1_m(active, (const int32_t *)p0, vlmax);
            const vint32m1_t vb = __riscv_vle32_v_i32m1_m(active, (const int32_t *)(p0 + 1), vlmax);
            const vint32m1_t vc = __riscv_vle32_v_i32m1_m(active, (const int32_t *)p1, vlmax);
            const vint32m1_t vd = __riscv_vle32_v_i32m1_m(active, (const int32_t *)(p1 + 1), vlmax);

            vint32m1_t vs = __riscv_vadd_vv_i32m1(va, vb, vlmax);
            vs = __riscv_vadd_vv_i32m1(vs, vc, vlmax);
            vs = __riscv_vadd_vv_i32m1(vs, vd, vlmax);

            vbool32_t mall = __riscv_vmseq_vv_i32m1_b32(va, vb, vlmax);
            mall = __riscv_vmand_mm_b32(mall, __riscv_vmseq_vv_i32m1_b32(va, vc, vlmax), vlmax);
            mall = __riscv_vmand_mm_b32(mall, __riscv_vmseq_vv_i32m1_b32(va, vd, vlmax), vlmax);

            const vbool32_t hits = __riscv_vmand_mm_b32(
                active,
                __riscv_vmand_mm_b32(
                    __riscv_vmnot_m_b32(mall, vlmax),
                    __riscv_vmseq_vx_i32m1_b32(vs, target, vlmax),
                    vlmax),
                vlmax);

            vcount = __riscv_vadd_vx_u32m1_m(hits, vcount, 1u, vlmax);
            c += (int)vlmax;
        }
    }

    const vuint32m1_t vtotal = __riscv_vredsum_vs_u32m1_u32m1(
        vcount, __riscv_vmv_v_x_u32m1(0, vlmax), vlmax);
    return (int)__riscv_vmv_x_s_u32m1_u32(vtotal);
}
