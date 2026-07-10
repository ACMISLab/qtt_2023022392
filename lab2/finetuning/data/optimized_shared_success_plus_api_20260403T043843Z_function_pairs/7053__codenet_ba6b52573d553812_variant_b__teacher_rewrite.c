/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7053
 * Dataset record id: teacher::codenet_ba6b52573d553812_variant_b::grounded_direct_v1
 * sample_id: codenet_ba6b52573d553812_variant_b
 * split: val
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
void matrix_digit_match(const int *a, const int *b, int rows, int cols, int stride,
                        int counts[2][10], int *hit, int *blow)
{
    int local_hit = 0;
    int local_blow = 0;

    for (int k = 0; k < 10; ++k) {
        counts[0][k] = 0;
        counts[1][k] = 0;
    }

    for (int br = 0; br < rows; br += 2) {
        int r_stop = (br + 2 < rows) ? (br + 2) : rows;
        for (int bc = 0; bc < cols; bc += 2) {
            int c_stop = (bc + 2 < cols) ? (bc + 2) : cols;
            for (int r = br; r < r_stop; ++r) {
                const int *pa = a + r * stride + bc;
                const int *pb = b + r * stride + bc;
                for (int c = bc; c < c_stop; ++c) {
                    int va = *pa++;
                    int vb = *pb++;

                    if (va == vb) {
                        ++local_hit;
                    }
                    if ((unsigned)va < 10u) {
                        ++counts[0][va];
                    }
                    if ((unsigned)vb < 10u) {
                        ++counts[1][vb];
                    }
                }
            }
        }
    }

    for (int k = 0; k < 10; ++k) {
        local_blow += (counts[0][k] < counts[1][k]) ? counts[0][k] : counts[1][k];
    }

    local_blow -= local_hit;
    if (local_blow < 0) {
        local_blow = 0;
    }

    if (hit) {
        *hit = local_hit;
    }
    if (blow) {
        *blow = local_blow;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void matrix_digit_match(const int *a, const int *b, int rows, int cols, int stride, int counts[2][10], int *hit, int *blow)
{
    for (int k = 0; k < 10; ++k) {
        counts[0][k] = 0;
        counts[1][k] = 0;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vuint32m1_t zero_max = __riscv_vmv_v_x_u32m1(0, vlmax);
    vuint32m1_t hit_acc = zero_max;
    vuint32m1_t a0 = zero_max, a1 = zero_max, a2 = zero_max, a3 = zero_max, a4 = zero_max;
    vuint32m1_t a5 = zero_max, a6 = zero_max, a7 = zero_max, a8 = zero_max, a9 = zero_max;
    vuint32m1_t b0 = zero_max, b1 = zero_max, b2 = zero_max, b3 = zero_max, b4 = zero_max;
    vuint32m1_t b5 = zero_max, b6 = zero_max, b7 = zero_max, b8 = zero_max, b9 = zero_max;

    for (int r = 0; r < rows; ++r) {
        const int *pa = a + r * stride;
        const int *pb = b + r * stride;
        int c = 0;

        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t va_vec = __riscv_vle32_v_i32m1(pa + c, vl);
            vint32m1_t vb_vec = __riscv_vle32_v_i32m1(pb + c, vl);
            vuint32m1_t z = __riscv_vmv_v_x_u32m1(0, vl);

            vbool32_t meq = __riscv_vmseq_vv_i32m1_b32(va_vec, vb_vec, vl);
            hit_acc = __riscv_vadd_vv_u32m1(hit_acc, __riscv_vmerge_vxm_u32m1(z, 1, meq, vl), vl);

            vbool32_t ma0 = __riscv_vmseq_vx_i32m1_b32(va_vec, 0, vl);
            vbool32_t mb0 = __riscv_vmseq_vx_i32m1_b32(vb_vec, 0, vl);
            a0 = __riscv_vadd_vv_u32m1(a0, __riscv_vmerge_vxm_u32m1(z, 1, ma0, vl), vl);
            b0 = __riscv_vadd_vv_u32m1(b0, __riscv_vmerge_vxm_u32m1(z, 1, mb0, vl), vl);

            vbool32_t ma1 = __riscv_vmseq_vx_i32m1_b32(va_vec, 1, vl);
            vbool32_t mb1 = __riscv_vmseq_vx_i32m1_b32(vb_vec, 1, vl);
            a1 = __riscv_vadd_vv_u32m1(a1, __riscv_vmerge_vxm_u32m1(z, 1, ma1, vl), vl);
            b1 = __riscv_vadd_vv_u32m1(b1, __riscv_vmerge_vxm_u32m1(z, 1, mb1, vl), vl);

            vbool32_t ma2 = __riscv_vmseq_vx_i32m1_b32(va_vec, 2, vl);
            vbool32_t mb2 = __riscv_vmseq_vx_i32m1_b32(vb_vec, 2, vl);
            a2 = __riscv_vadd_vv_u32m1(a2, __riscv_vmerge_vxm_u32m1(z, 1, ma2, vl), vl);
            b2 = __riscv_vadd_vv_u32m1(b2, __riscv_vmerge_vxm_u32m1(z, 1, mb2, vl), vl);

            vbool32_t ma3 = __riscv_vmseq_vx_i32m1_b32(va_vec, 3, vl);
            vbool32_t mb3 = __riscv_vmseq_vx_i32m1_b32(vb_vec, 3, vl);
            a3 = __riscv_vadd_vv_u32m1(a3, __riscv_vmerge_vxm_u32m1(z, 1, ma3, vl), vl);
            b3 = __riscv_vadd_vv_u32m1(b3, __riscv_vmerge_vxm_u32m1(z, 1, mb3, vl), vl);

            vbool32_t ma4 = __riscv_vmseq_vx_i32m1_b32(va_vec, 4, vl);
            vbool32_t mb4 = __riscv_vmseq_vx_i32m1_b32(vb_vec, 4, vl);
            a4 = __riscv_vadd_vv_u32m1(a4, __riscv_vmerge_vxm_u32m1(z, 1, ma4, vl), vl);
            b4 = __riscv_vadd_vv_u32m1(b4, __riscv_vmerge_vxm_u32m1(z, 1, mb4, vl), vl);

            vbool32_t ma5 = __riscv_vmseq_vx_i32m1_b32(va_vec, 5, vl);
            vbool32_t mb5 = __riscv_vmseq_vx_i32m1_b32(vb_vec, 5, vl);
            a5 = __riscv_vadd_vv_u32m1(a5, __riscv_vmerge_vxm_u32m1(z, 1, ma5, vl), vl);
            b5 = __riscv_vadd_vv_u32m1(b5, __riscv_vmerge_vxm_u32m1(z, 1, mb5, vl), vl);

            vbool32_t ma6 = __riscv_vmseq_vx_i32m1_b32(va_vec, 6, vl);
            vbool32_t mb6 = __riscv_vmseq_vx_i32m1_b32(vb_vec, 6, vl);
            a6 = __riscv_vadd_vv_u32m1(a6, __riscv_vmerge_vxm_u32m1(z, 1, ma6, vl), vl);
            b6 = __riscv_vadd_vv_u32m1(b6, __riscv_vmerge_vxm_u32m1(z, 1, mb6, vl), vl);

            vbool32_t ma7 = __riscv_vmseq_vx_i32m1_b32(va_vec, 7, vl);
            vbool32_t mb7 = __riscv_vmseq_vx_i32m1_b32(vb_vec, 7, vl);
            a7 = __riscv_vadd_vv_u32m1(a7, __riscv_vmerge_vxm_u32m1(z, 1, ma7, vl), vl);
            b7 = __riscv_vadd_vv_u32m1(b7, __riscv_vmerge_vxm_u32m1(z, 1, mb7, vl), vl);

            vbool32_t ma8 = __riscv_vmseq_vx_i32m1_b32(va_vec, 8, vl);
            vbool32_t mb8 = __riscv_vmseq_vx_i32m1_b32(vb_vec, 8, vl);
            a8 = __riscv_vadd_vv_u32m1(a8, __riscv_vmerge_vxm_u32m1(z, 1, ma8, vl), vl);
            b8 = __riscv_vadd_vv_u32m1(b8, __riscv_vmerge_vxm_u32m1(z, 1, mb8, vl), vl);

            vbool32_t ma9 = __riscv_vmseq_vx_i32m1_b32(va_vec, 9, vl);
            vbool32_t mb9 = __riscv_vmseq_vx_i32m1_b32(vb_vec, 9, vl);
            a9 = __riscv_vadd_vv_u32m1(a9, __riscv_vmerge_vxm_u32m1(z, 1, ma9, vl), vl);
            b9 = __riscv_vadd_vv_u32m1(b9, __riscv_vmerge_vxm_u32m1(z, 1, mb9, vl), vl);

            c += (int)vl;
        }
    }

    __riscv_vsetvl_e32m1(vlmax);
    vuint32m1_t red_init = __riscv_vmv_v_x_u32m1(0, vlmax);
    int local_hit = (int)__riscv_vmv_x_s_u32m1_u32(__riscv_vredsum_vs_u32m1_u32m1(hit_acc, red_init, vlmax));

    counts[0][0] = (int)__riscv_vmv_x_s_u32m1_u32(__riscv_vredsum_vs_u32m1_u32m1(a0, red_init, vlmax));
    counts[0][1] = (int)__riscv_vmv_x_s_u32m1_u32(__riscv_vredsum_vs_u32m1_u32m1(a1, red_init, vlmax));
    counts[0][2] = (int)__riscv_vmv_x_s_u32m1_u32(__riscv_vredsum_vs_u32m1_u32m1(a2, red_init, vlmax));
    counts[0][3] = (int)__riscv_vmv_x_s_u32m1_u32(__riscv_vredsum_vs_u32m1_u32m1(a3, red_init, vlmax));
    counts[0][4] = (int)__riscv_vmv_x_s_u32m1_u32(__riscv_vredsum_vs_u32m1_u32m1(a4, red_init, vlmax));
    counts[0][5] = (int)__riscv_vmv_x_s_u32m1_u32(__riscv_vredsum_vs_u32m1_u32m1(a5, red_init, vlmax));
    counts[0][6] = (int)__riscv_vmv_x_s_u32m1_u32(__riscv_vredsum_vs_u32m1_u32m1(a6, red_init, vlmax));
    counts[0][7] = (int)__riscv_vmv_x_s_u32m1_u32(__riscv_vredsum_vs_u32m1_u32m1(a7, red_init, vlmax));
    counts[0][8] = (int)__riscv_vmv_x_s_u32m1_u32(__riscv_vredsum_vs_u32m1_u32m1(a8, red_init, vlmax));
    counts[0][9] = (int)__riscv_vmv_x_s_u32m1_u32(__riscv_vredsum_vs_u32m1_u32m1(a9, red_init, vlmax));

    counts[1][0] = (int)__riscv_vmv_x_s_u32m1_u32(__riscv_vredsum_vs_u32m1_u32m1(b0, red_init, vlmax));
    counts[1][1] = (int)__riscv_vmv_x_s_u32m1_u32(__riscv_vredsum_vs_u32m1_u32m1(b1, red_init, vlmax));
    counts[1][2] = (int)__riscv_vmv_x_s_u32m1_u32(__riscv_vredsum_vs_u32m1_u32m1(b2, red_init, vlmax));
    counts[1][3] = (int)__riscv_vmv_x_s_u32m1_u32(__riscv_vredsum_vs_u32m1_u32m1(b3, red_init, vlmax));
    counts[1][4] = (int)__riscv_vmv_x_s_u32m1_u32(__riscv_vredsum_vs_u32m1_u32m1(b4, red_init, vlmax));
    counts[1][5] = (int)__riscv_vmv_x_s_u32m1_u32(__riscv_vredsum_vs_u32m1_u32m1(b5, red_init, vlmax));
    counts[1][6] = (int)__riscv_vmv_x_s_u32m1_u32(__riscv_vredsum_vs_u32m1_u32m1(b6, red_init, vlmax));
    counts[1][7] = (int)__riscv_vmv_x_s_u32m1_u32(__riscv_vredsum_vs_u32m1_u32m1(b7, red_init, vlmax));
    counts[1][8] = (int)__riscv_vmv_x_s_u32m1_u32(__riscv_vredsum_vs_u32m1_u32m1(b8, red_init, vlmax));
    counts[1][9] = (int)__riscv_vmv_x_s_u32m1_u32(__riscv_vredsum_vs_u32m1_u32m1(b9, red_init, vlmax));

    int local_blow = 0;
    for (int k = 0; k < 10; ++k) {
        local_blow += (counts[0][k] < counts[1][k]) ? counts[0][k] : counts[1][k];
    }
    local_blow -= local_hit;
    if (local_blow < 0) {
        local_blow = 0;
    }

    if (hit) {
        *hit = local_hit;
    }
    if (blow) {
        *blow = local_blow;
    }
}
