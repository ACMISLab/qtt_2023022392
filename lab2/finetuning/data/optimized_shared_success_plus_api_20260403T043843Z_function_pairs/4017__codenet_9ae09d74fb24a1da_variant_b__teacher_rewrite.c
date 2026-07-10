/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4017
 * Dataset record id: teacher::codenet_9ae09d74fb24a1da_variant_b::grounded_direct_v1
 * sample_id: codenet_9ae09d74fb24a1da_variant_b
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
int accumulate_descending_block_area(const int *matrix, int rows, int cols, int lda, int upper, int d) {
    if (!matrix || rows <= 0 || cols <= 0 || lda < cols || upper <= 0 || d <= 0) {
        return 0;
    }

    int s = 0;
    for (int i = 0; i < upper; ++i) {
        int x = (600 - d) - i * d;
        if (x < 0) {
            break;
        }

        int r = x % rows;
        int c = (x / d) % cols;

        int local = 0;
        for (int br = 0; br < 2; ++br) {
            int rr = r + br;
            if (rr >= rows) {
                break;
            }
            for (int bc = 0; bc < 2; ++bc) {
                int cc = c + bc;
                if (cc >= cols) {
                    break;
                }
                local += matrix[rr * lda + cc];
            }
        }

        s += local * d;
    }

    return s;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int accumulate_descending_block_area(const int *matrix, int rows, int cols, int lda, int upper, int d) {
    if (!matrix || rows <= 0 || cols <= 0 || lda < cols || upper <= 0 || d <= 0) {
        return 0;
    }

    int x0 = 600 - d;
    if (x0 < 0) {
        return 0;
    }

    int max_i = x0 / d;
    int iter = upper;
    int limit = max_i + 1;
    if (iter > limit) {
        iter = limit;
    }
    if (iter <= 0) {
        return 0;
    }

    const size_t vl = __riscv_vsetvlmax_e32m1();
    const vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);

    const vuint32m1_t vx0 = __riscv_vmv_v_x_u32m1((uint32_t)x0, vl);
    const vuint32m1_t vq0 = __riscv_vmv_v_x_u32m1((uint32_t)max_i, vl);

    vint32m1_t vacc = vzero;

    for (int i = 0; i < iter; i += (int)vl) {
        vuint32m1_t vi = __riscv_vadd_vx_u32m1(vid, (uint32_t)i, vl);
        vbool32_t m_active = __riscv_vmsltu_vx_u32m1_b32(vi, (uint32_t)iter, vl);

        vuint32m1_t vprod = __riscv_vmul_vx_u32m1(vi, (uint32_t)d, vl);
        vuint32m1_t vx = __riscv_vsub_vv_u32m1(vx0, vprod, vl);
        vuint32m1_t vr = __riscv_vremu_vx_u32m1(vx, (uint32_t)rows, vl);

        vuint32m1_t vq = __riscv_vsub_vv_u32m1(vq0, vi, vl);
        vuint32m1_t vc = __riscv_vremu_vx_u32m1(vq, (uint32_t)cols, vl);

        vbool32_t m_r1 = __riscv_vmsne_vx_u32m1_b32(vr, (uint32_t)(rows - 1), vl);
        vbool32_t m_c1 = __riscv_vmsne_vx_u32m1_b32(vc, (uint32_t)(cols - 1), vl);
        vbool32_t m_r1c1 = __riscv_vmand_mm_b32(m_r1, m_c1, vl);

        m_r1 = __riscv_vmand_mm_b32(m_r1, m_active, vl);
        m_c1 = __riscv_vmand_mm_b32(m_c1, m_active, vl);
        m_r1c1 = __riscv_vmand_mm_b32(m_r1c1, m_active, vl);

        vuint32m1_t vidx0 = __riscv_vmul_vx_u32m1(vr, (uint32_t)lda, vl);
        vidx0 = __riscv_vadd_vv_u32m1(vidx0, vc, vl);

        vuint32m1_t voff0 = __riscv_vsll_vx_u32m1(vidx0, 2, vl);
        vuint32m1_t voff1 = __riscv_vsll_vx_u32m1(__riscv_vadd_vx_u32m1(vidx0, 1, vl), 2, vl);

        vuint32m1_t vidx2 = __riscv_vadd_vx_u32m1(vidx0, (uint32_t)lda, vl);
        vuint32m1_t voff2 = __riscv_vsll_vx_u32m1(vidx2, 2, vl);
        vuint32m1_t voff3 = __riscv_vsll_vx_u32m1(__riscv_vadd_vx_u32m1(vidx2, 1, vl), 2, vl);

        vint32m1_t v0 = __riscv_vloxei32_v_i32m1_m(m_active, (const int32_t *)matrix, voff0, vl);
        vint32m1_t v1 = __riscv_vloxei32_v_i32m1_m(m_c1, (const int32_t *)matrix, voff1, vl);
        vint32m1_t v2 = __riscv_vloxei32_v_i32m1_m(m_r1, (const int32_t *)matrix, voff2, vl);
        vint32m1_t v3 = __riscv_vloxei32_v_i32m1_m(m_r1c1, (const int32_t *)matrix, voff3, vl);

        v0 = __riscv_vmerge_vvm_i32m1(vzero, v0, m_active, vl);
        v1 = __riscv_vmerge_vvm_i32m1(vzero, v1, m_c1, vl);
        v2 = __riscv_vmerge_vvm_i32m1(vzero, v2, m_r1, vl);
        v3 = __riscv_vmerge_vvm_i32m1(vzero, v3, m_r1c1, vl);

        vint32m1_t vlocal = __riscv_vadd_vv_i32m1(v0, v1, vl);
        vlocal = __riscv_vadd_vv_i32m1(vlocal, v2, vl);
        vlocal = __riscv_vadd_vv_i32m1(vlocal, v3, vl);
        vlocal = __riscv_vmul_vx_i32m1(vlocal, d, vl);

        vacc = __riscv_vadd_vv_i32m1(vacc, vlocal, vl);
    }

    vint32m1_t vres = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vl);
    return __riscv_vmv_x_s_i32m1_i32(vres);
}
