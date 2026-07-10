/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3917
 * Dataset record id: teacher::codenet_95b1d22ec5f9d13a_simple_seed::grounded_direct_v1
 * sample_id: codenet_95b1d22ec5f9d13a_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
int update_sum_score(int h, const int (*restrict puzzle)[5], int sum_score) {
    for (int i = h - 1; i >= 0; --i) {
        int delete_start = 0;
        int delete_end = 0;

        for (int j = 0; j < 3; ++j) {
            int v = puzzle[i][j];
            if (delete_end == 0 && v != 0 && v == puzzle[i][j + 1] && v == puzzle[i][j + 2]) {
                delete_start = j;
                delete_end = 3;
                if (j == 0 && v == puzzle[i][3]) {
                    delete_end = (v == puzzle[i][4]) ? 5 : 4;
                } else if (j == 1 && v == puzzle[i][4]) {
                    delete_end = 4;
                }
            }
        }

        if (delete_end != 0) {
            sum_score += puzzle[i][delete_start] * delete_end;
        }
    }

    return sum_score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int update_sum_score(int h, const int (*restrict puzzle)[5], int sum_score)
{
    if (h <= 0) {
        return sum_score;
    }

    const size_t n = (size_t)h;
    const ptrdiff_t stride = (ptrdiff_t)(5 * sizeof(int32_t));
    const size_t vlmax = __riscv_vsetvl_e32m1(n);

    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);

    const int32_t *p0 = (const int32_t *)&puzzle[0][0];
    const int32_t *p1 = p0 + 1;
    const int32_t *p2 = p0 + 2;
    const int32_t *p3 = p0 + 3;
    const int32_t *p4 = p0 + 4;

    size_t i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1(n - i);

        vint32m1_t v0 = __riscv_vlse32_v_i32m1(p0, stride, vl);
        vint32m1_t v1 = __riscv_vlse32_v_i32m1(p1, stride, vl);
        vint32m1_t v2 = __riscv_vlse32_v_i32m1(p2, stride, vl);
        vint32m1_t v3 = __riscv_vlse32_v_i32m1(p3, stride, vl);
        vint32m1_t v4 = __riscv_vlse32_v_i32m1(p4, stride, vl);

        vbool32_t nz0 = __riscv_vmsne_vx_i32m1_b32(v0, 0, vl);
        vbool32_t nz1 = __riscv_vmsne_vx_i32m1_b32(v1, 0, vl);
        vbool32_t nz2 = __riscv_vmsne_vx_i32m1_b32(v2, 0, vl);

        vbool32_t eq01 = __riscv_vmseq_vv_i32m1_b32(v0, v1, vl);
        vbool32_t eq02 = __riscv_vmseq_vv_i32m1_b32(v0, v2, vl);
        vbool32_t eq12 = __riscv_vmseq_vv_i32m1_b32(v1, v2, vl);
        vbool32_t eq13 = __riscv_vmseq_vv_i32m1_b32(v1, v3, vl);
        vbool32_t eq23 = __riscv_vmseq_vv_i32m1_b32(v2, v3, vl);
        vbool32_t eq24 = __riscv_vmseq_vv_i32m1_b32(v2, v4, vl);

        vbool32_t mask0 = __riscv_vmand_mm_b32(nz0, __riscv_vmand_mm_b32(eq01, eq02, vl), vl);
        vbool32_t mask1_raw = __riscv_vmand_mm_b32(nz1, __riscv_vmand_mm_b32(eq12, eq13, vl), vl);
        vbool32_t mask2_raw = __riscv_vmand_mm_b32(nz2, __riscv_vmand_mm_b32(eq23, eq24, vl), vl);

        vbool32_t mask1 = __riscv_vmand_mm_b32(mask1_raw, __riscv_vmnot_m_b32(mask0, vl), vl);
        vbool32_t mask2 = __riscv_vmand_mm_b32(mask2_raw, __riscv_vmnot_m_b32(__riscv_vmor_mm_b32(mask0, mask1_raw, vl), vl), vl);

        vbool32_t mask0_ext4 = __riscv_vmand_mm_b32(mask0, __riscv_vmseq_vv_i32m1_b32(v0, v3, vl), vl);
        vbool32_t mask0_ext5 = __riscv_vmand_mm_b32(mask0_ext4, __riscv_vmseq_vv_i32m1_b32(v0, v4, vl), vl);
        vbool32_t mask1_ext4 = __riscv_vmand_mm_b32(mask1, __riscv_vmseq_vv_i32m1_b32(v1, v4, vl), vl);

        vint32m1_t v0s3 = __riscv_vmul_vx_i32m1(v0, 3, vl);
        vint32m1_t v0s4 = __riscv_vmul_vx_i32m1(v0, 4, vl);
        vint32m1_t v0s5 = __riscv_vmul_vx_i32m1(v0, 5, vl);
        vint32m1_t v0score = __riscv_vmerge_vvm_i32m1(v0s3, v0s4, mask0_ext4, vl);
        v0score = __riscv_vmerge_vvm_i32m1(v0score, v0s5, mask0_ext5, vl);

        vint32m1_t v1s3 = __riscv_vmul_vx_i32m1(v1, 3, vl);
        vint32m1_t v1s4 = __riscv_vmul_vx_i32m1(v1, 4, vl);
        vint32m1_t v1score = __riscv_vmerge_vvm_i32m1(v1s3, v1s4, mask1_ext4, vl);

        vint32m1_t v2score = __riscv_vmul_vx_i32m1(v2, 3, vl);

        vint32m1_t vscore = __riscv_vmv_v_x_i32m1(0, vl);
        vscore = __riscv_vmerge_vvm_i32m1(vscore, v0score, mask0, vl);
        vscore = __riscv_vmerge_vvm_i32m1(vscore, v1score, mask1, vl);
        vscore = __riscv_vmerge_vvm_i32m1(vscore, v2score, mask2, vl);

        vsum = __riscv_vadd_vv_i32m1(vsum, vscore, vl);

        size_t step = vl * 5;
        p0 += step;
        p1 += step;
        p2 += step;
        p3 += step;
        p4 += step;
        i += vl;
    }

    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vsum, __riscv_vmv_v_x_i32m1(0, vlmax), vlmax);
    int32_t add = __riscv_vmv_x_s_i32m1_i32(vred);

    return sum_score + (int)add;
}
